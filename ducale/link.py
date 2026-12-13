"""MAVLink I/O for PX4: State snapshot, the real MavLink link, and a DryRunLink simulator.

This is the layer that builds actual MAVLink messages. Both links expose the same
small API (state, wait_until, arm, takeoff, land, rtl, hold, reposition, set_speed),
so the executor and tests never touch pymavlink directly. Link methods raise
LinkError when the autopilot rejects a command.

Altitude convention: everything user-facing is metres above home (rel_alt);
MAVLink positions use AMSL, so home_amsl = alt_amsl - rel_alt bridges the two.
"""
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, replace

from .errors import LinkError
from .geometry import NAN, EARTH_R, angle_diff, body_to_ne, ne_between, offset_latlon  # noqa: F401 (re-exported)

# MAV_CMD ids
CMD_NAV_RETURN_TO_LAUNCH = 20
CMD_NAV_TAKEOFF = 22
CMD_DO_SET_MODE = 176
CMD_DO_CHANGE_SPEED = 178
CMD_DO_REPOSITION = 192
CMD_DO_ORBIT = 34
CMD_COMPONENT_ARM_DISARM = 400
CMD_SET_MESSAGE_INTERVAL = 511
CMD_REQUEST_MESSAGE = 512

# PX4 custom modes (DO_SET_MODE param2 = main, param3 = sub)
MAIN_AUTO = 4
SUB_LOITER, SUB_LAND = 3, 6
MAIN_NAMES = {1: "MANUAL", 2: "ALTCTL", 3: "POSCTL", 4: "AUTO", 5: "ACRO", 6: "OFFBOARD", 7: "STABILIZED"}
SUB_NAMES = {1: "READY", 2: "TAKEOFF", 3: "HOLD", 4: "MISSION", 5: "RTL", 6: "LAND", 7: "RTGS",
             8: "FOLLOW", 9: "PRECLAND"}
ACK_NAMES = {0: "ACCEPTED", 1: "TEMPORARILY_REJECTED", 2: "DENIED", 3: "UNSUPPORTED", 4: "FAILED",
             5: "IN_PROGRESS", 6: "CANCELLED"}


@dataclass
class State:
    lat: float = NAN
    lon: float = NAN
    alt_amsl: float = NAN
    rel_alt: float = 0.0       # metres above home
    heading: float = 0.0       # degrees, 0 = north, clockwise
    roll: float = 0.0          # degrees, positive = right wing down (ATTITUDE)
    pitch: float = 0.0         # degrees, positive = nose up (ATTITUDE)
    groundspeed: float = 0.0
    vz: float = 0.0            # m/s, positive = descending
    armed: bool = False
    airborne: bool = False
    mode: str = "UNKNOWN"
    mav_state: int = -1        # MAVLink system status of the heartbeat: 3 STANDBY (ready to fly), 4 ACTIVE, 5 CRITICAL...; -1 = not reported
    landed_state: int = 0      # EXTENDED_SYS_STATE: 1 on the ground, 2 in the air, 3 taking off, 4 landing; 0 = not reported
    battery_pct: int = -1
    battery_v: float = NAN
    gps_fix: int = 0
    sats: int = 0
    home_lat: float = NAN
    home_lon: float = NAN
    takeoff_alt: float = 2.5   # PX4 MIS_TAKEOFF_ALT, metres above home
    rc_ok: object = None       # the autopilot receives the RC sticks: True / False; None = not reported (RC_CHANNELS all zero = no RC signal)

    @property
    def home_amsl(self):
        return self.alt_amsl - self.rel_alt


# ----------------------------------------------------------------------- real link
class MavLink:
    """pymavlink connection to PX4. PX4 SITL sends to the onboard API on UDP 14540."""

    HEARTBEAT_PERIOD = 1.0

    def __init__(self, conn="udpin:0.0.0.0:14540", timeout=3, settle=2.0):
        """Connect: wait up to `timeout` s for a PX4 heartbeat, then for the first telemetry, at most `settle` s and usually about half a second: as soon as the
        battery and the GPS state are known, and the position too when the GPS has a 3D fix (a vehicle that reports no fix will not send one: not worth waiting for).
        A vehicle without a position estimate (indoors, no GPS fix yet) still connects: its position is unknown (NaN) until it has one, and the gate refuses the
        flight commands meanwhile. What arrives later (position, home, the takeoff altitude parameter) is picked up by state()."""
        from pymavlink import mavutil
        self.m = mavutil.mavlink_connection(conn, source_system=255, source_component=190)
        self.msgs, self.acks = {}, {}
        self.texts = deque(maxlen=5)
        self.params = {}
        self.takeoff_alt = 2.5
        self._home_req = 0.0
        self.conn, self.last_rx, self._closed = conn, time.time(), False
        deadline = time.time() + timeout
        hb = None
        while time.time() < deadline and hb is None:
            msg = self.m.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
            if msg is not None and msg.autopilot == 12 and msg.type != 6:  # PX4, not a GCS
                hb = msg
        if hb is None:
            self.m.close()  # free the UDP port again
            raise LinkError(f"no PX4 heartbeat on {conn} after {timeout}s")
        self.sys, self.comp = hb.get_srcSystem(), hb.get_srcComponent()
        self._lock = threading.Lock()
        try:
            threading.Thread(target=self._heartbeat, daemon=True).start()  # PX4 wants a GCS heartbeat to arm
            for msg_id, hz in ((1, 2), (24, 2), (33, 10), (74, 5), (245, 2), (30, 10)):    # 30 = ATTITUDE
                self._cmd(CMD_SET_MESSAGE_INTERVAL, msg_id, 1e6 / hz, name="set_interval", check=False)
            self._request(242)  # HOME_POSITION
            self.msgs["HEARTBEAT"] = hb
            self._request_param("MIS_TAKEOFF_ALT")      # the answer comes late on a busy link: not waited for, state() picks it up
            wanted = ("GLOBAL_POSITION_INT", "GPS_RAW_INT", "SYS_STATUS", "EXTENDED_SYS_STATE", "HOME_POSITION")
            start = time.time()
            end = start + settle
            while time.time() < end and not all(t in self.msgs for t in wanted):
                if time.time() - start >= 0.5 and "SYS_STATUS" in self.msgs and "GPS_RAW_INT" in self.msgs and (
                        "GLOBAL_POSITION_INT" in self.msgs or self.msgs["GPS_RAW_INT"].fix_type < 3):
                    break                                                  # enough: a position that is coming has come, or none is coming
                self._recv(0.1)
            self.no_position = "GLOBAL_POSITION_INT" not in self.msgs      # no estimate (yet): it comes by itself when there is one
        except BaseException:
            self.close()                    # a failed attempt must not leave its socket and its heartbeat thread behind (the retries add up)
            raise

    def _heartbeat(self):
        while not self._closed:
            with self._lock:
                self.m.mav.heartbeat_send(6, 8, 0, 0, 4)  # MAV_TYPE_GCS, MAV_AUTOPILOT_INVALID
            time.sleep(self.HEARTBEAT_PERIOD)

    def age(self):
        """Seconds since the autopilot last sent anything: how long it has been silent."""
        return time.time() - self.last_rx

    def close(self):
        self._closed = True
        try:
            self.m.close()
        except Exception:
            pass

    # -- message plumbing
    def _recv(self, timeout):
        msg = self.m.recv_match(blocking=timeout > 0, timeout=timeout or None)
        if msg is None or msg.get_srcSystem() != getattr(self, "sys", msg.get_srcSystem()):
            return msg
        t = msg.get_type()
        self.msgs[t] = msg
        self.last_rx = time.time()
        if t == "COMMAND_ACK":
            self.acks[msg.command] = msg.result
        elif t == "STATUSTEXT":
            self.texts.append(msg.text)
        elif t == "PARAM_VALUE":
            self.params[msg.param_id] = msg.param_value
        return msg

    def _drain(self):
        while self._recv(0) is not None:
            pass

    def _wait_ack(self, cmd, timeout=3.0):
        end = time.time() + timeout
        while time.time() < end:
            if cmd in self.acks:
                return self.acks[cmd]
            self._recv(0.1)
        return None

    def _check_ack(self, cmd, name, check):
        res = self._wait_ack(cmd)
        if not check:
            return
        if res is None:
            raise LinkError(f"{name}: no acknowledgement from the autopilot")
        if res not in (0, 5):
            end = time.time() + 0.5  # PX4 sends the reason as a STATUSTEXT just after the ack
            while time.time() < end:
                self._recv(0.1)
            hint = f" ({self.texts[-1]})" if self.texts else ""
            raise LinkError(f"{name} rejected: {ACK_NAMES.get(res, res)}{hint}")

    def _cmd(self, cmd, *params, name, check=True):
        p = list(params) + [0.0] * (7 - len(params))
        self.acks.pop(cmd, None)
        with self._lock:
            self.m.mav.command_long_send(self.sys, self.comp, cmd, 0, *p)
        self._check_ack(cmd, name, check)

    def _request(self, msg_id):
        with self._lock:
            self.m.mav.command_long_send(self.sys, self.comp, CMD_REQUEST_MESSAGE, 0, msg_id, 0, 0, 0, 0, 0, 0)

    def _request_param(self, name):
        """Ask for a parameter without waiting: the answer is stored by _recv in self.params."""
        with self._lock:
            self.m.mav.param_request_read_send(self.sys, self.comp, name.encode(), -1)

    def get_param(self, name, timeout=3.0):
        """Read one float parameter from the autopilot; None if it does not answer."""
        self.params.pop(name, None)
        with self._lock:
            self.m.mav.param_request_read_send(self.sys, self.comp, name.encode(), -1)
        end = time.time() + timeout
        while name not in self.params and time.time() < end:
            self._recv(0.1)
        return self.params.get(name)

    # -- telemetry
    def state(self):
        self._drain()
        if "MIS_TAKEOFF_ALT" in self.params:               # asked at connect, answered when the link had time
            self.takeoff_alt = float(self.params["MIS_TAKEOFF_ALT"])
        if "HOME_POSITION" not in self.msgs and time.time() - self._home_req > 3:
            self._home_req = time.time()
            self._request(242)
        g = self.msgs.get("GLOBAL_POSITION_INT")
        if g is None:                                  # no position estimate: unknown, not zero (the gate then refuses what needs a position)
            s = State(takeoff_alt=self.takeoff_alt)
        else:
            s = State(takeoff_alt=self.takeoff_alt, lat=g.lat / 1e7, lon=g.lon / 1e7, alt_amsl=g.alt / 1e3, rel_alt=g.relative_alt / 1e3,
                      heading=(g.hdg / 100.0) if g.hdg != 65535 else 0.0, vz=g.vz / 100.0)
        att = self.msgs.get("ATTITUDE")
        if att is not None:                           # the attitude the autopilot estimates: what the camera is looking along
            s.roll, s.pitch = math.degrees(att.roll), math.degrees(att.pitch)
            s.heading = math.degrees(att.yaw) % 360.0
        if "VFR_HUD" in self.msgs:
            s.groundspeed = self.msgs["VFR_HUD"].groundspeed
        hb = self.msgs.get("HEARTBEAT")
        if hb is not None:
            s.armed = bool(hb.base_mode & 128)
            s.mav_state = getattr(hb, "system_status", -1)
            main, sub = (hb.custom_mode >> 16) & 0xFF, (hb.custom_mode >> 24) & 0xFF
            s.mode = MAIN_NAMES.get(main, f"MODE{main}")
            if main == MAIN_AUTO:
                s.mode += "." + SUB_NAMES.get(sub, str(sub))
            elif main == 3 and sub == 1:                       # PX4_CUSTOM_SUB_MODE_POSCTL_ORBIT: DO_ORBIT puts the vehicle in the position-control family
                s.mode += ".ORBIT"
        rc = self.msgs.get("RC_CHANNELS")
        if rc is not None:
            s.rc_ok = any(getattr(rc, f"chan{i}_raw", 0) not in (0, 65535) for i in range(1, 5))
        ext = self.msgs.get("EXTENDED_SYS_STATE")
        s.airborne = (ext.landed_state in (2, 3, 4)) if ext is not None else (s.armed and s.rel_alt > 1.0)
        s.landed_state = ext.landed_state if ext is not None else 0
        if "SYS_STATUS" in self.msgs:
            ss = self.msgs["SYS_STATUS"]
            s.battery_pct = ss.battery_remaining
            s.battery_v = ss.voltage_battery / 1e3 if ss.voltage_battery != 65535 else NAN
        if "GPS_RAW_INT" in self.msgs:
            s.gps_fix, s.sats = self.msgs["GPS_RAW_INT"].fix_type, self.msgs["GPS_RAW_INT"].satellites_visible
        if "HOME_POSITION" in self.msgs:
            h = self.msgs["HOME_POSITION"]
            s.home_lat, s.home_lon = h.latitude / 1e7, h.longitude / 1e7
        return s

    def wait_until(self, pred, timeout, period=0.2):
        end = time.time() + timeout
        while True:
            if pred(self.state()):
                return True
            if time.time() >= end:
                return False
            self._recv(period)

    # -- commands (the JSON -> MAVLink translation)
    def arm(self, on):
        self._cmd(CMD_COMPONENT_ARM_DISARM, 1.0 if on else 0.0, name="arm" if on else "disarm")

    def takeoff(self, amsl):
        # p1 pitch (unused on multicopters), p4 yaw / p5 lat / p6 lon NaN = current, p7 altitude AMSL
        self._cmd(CMD_NAV_TAKEOFF, 0, 0, 0, NAN, NAN, NAN, amsl, name="takeoff")

    def land(self):
        self._cmd(CMD_DO_SET_MODE, 1, MAIN_AUTO, SUB_LAND, name="land")

    def rtl(self):
        self._cmd(CMD_NAV_RETURN_TO_LAUNCH, name="return-to-launch")

    def hold(self):
        self._cmd(CMD_DO_SET_MODE, 1, MAIN_AUTO, SUB_LOITER, name="hold")

    def reposition(self, lat, lon, amsl, yaw_rad=NAN, speed=-1.0):
        # COMMAND_INT keeps full lat/lon precision (COMMAND_LONG floats lose ~0.5 m). param2=1: change mode.
        self.acks.pop(CMD_DO_REPOSITION, None)
        with self._lock:
            self.m.mav.command_int_send(self.sys, self.comp, 0, CMD_DO_REPOSITION, 0, 0,
                                        speed, 1, 0, yaw_rad, int(round(lat * 1e7)), int(round(lon * 1e7)), amsl)
        self._check_ack(CMD_DO_REPOSITION, "reposition", True)

    def orbit(self, lat, lon, amsl, radius_m, speed_ms):
        """MAV_CMD_DO_ORBIT around (lat, lon) at altitude amsl: radius_m > 0 is clockwise, speed_ms the tangential speed, the nose toward the centre
        (yaw behaviour 0). It never ends by itself: hover (or any other mode) ends it. Tried on PX4 SITL: accepted, the vehicle reports POSCTL / orbit."""
        self.acks.pop(CMD_DO_ORBIT, None)
        with self._lock:
            self.m.mav.command_int_send(self.sys, self.comp, 0, CMD_DO_ORBIT, 0, 0,
                                        radius_m, speed_ms, 0, NAN, int(round(lat * 1e7)), int(round(lon * 1e7)), amsl)
        self._check_ack(CMD_DO_ORBIT, "orbit", True)

    def set_speed(self, mps):
        self._cmd(CMD_DO_CHANGE_SPEED, 1, mps, -1, 0, name="set_speed", check=False)


# ----------------------------------------------------------------------- dry-run link
class NoLink:
    """Stand-in when no vehicle is connected: camera commands still work, anything that needs the drone is
    refused up front by the agent. Every vehicle method raises, so nothing can silently 'succeed'."""
    connected = False
    conn = None

    def state(self):
        return State()

    def close(self):
        pass

    def hold(self):
        pass  # Ctrl-C handler: nothing to hold

    def wait_until(self, *a, **k):
        return False

    def _no(self, *a, **k):
        raise LinkError("no drone connected")

    arm = takeoff = land = rtl = reposition = set_speed = get_param = _no


class DryRunLink:
    """Prints the MAVLink messages that would be sent and teleports a fake vehicle. No hardware needed."""

    conn = "dry-run"

    def age(self):
        return 0.0

    def close(self):
        pass

    def __init__(self, state=None, echo=True):
        lat, lon = 47.397742, 8.545594
        self.s = state or State(lat=lat, lon=lon, alt_amsl=488.0, rel_alt=0.0, heading=0.0,
                                gps_fix=3, sats=12, battery_pct=100, battery_v=16.2,
                                mode="AUTO.READY", mav_state=3, home_lat=lat, home_lon=lon)
        self.sent, self.echo = [], echo

    def _log(self, text):
        self.sent.append(text)
        if self.echo:
            print(f"    [dry-run] {text}")

    def state(self):
        return replace(self.s)

    simulated = True          # nothing really moves: a step that waits for the vehicle to do something over time (a lap of an orbit) does not wait

    def wait_until(self, pred, timeout, period=0.2):
        return pred(self.s)

    def arm(self, on):
        self._log(f"COMMAND_LONG MAV_CMD_COMPONENT_ARM_DISARM param1={int(on)}")
        self.s.armed = on

    def takeoff(self, amsl):
        self._log(f"COMMAND_LONG MAV_CMD_NAV_TAKEOFF param7(alt AMSL)={amsl:.2f}")
        self.s.alt_amsl, self.s.rel_alt = amsl, amsl - self.s.home_amsl
        self.s.airborne, self.s.mode = True, "AUTO.HOLD"

    def land(self):
        self._log("COMMAND_LONG MAV_CMD_DO_SET_MODE custom main=AUTO sub=LAND")
        self._ground()

    def rtl(self):
        self._log("COMMAND_LONG MAV_CMD_NAV_RETURN_TO_LAUNCH")
        self.s.lat, self.s.lon = self.s.home_lat, self.s.home_lon
        self._ground()

    def _ground(self):
        self.s.alt_amsl, self.s.rel_alt = self.s.home_amsl, 0.0
        self.s.airborne = self.s.armed = False

    def hold(self):
        self._log("COMMAND_LONG MAV_CMD_DO_SET_MODE custom main=AUTO sub=LOITER")
        self.s.mode = "AUTO.HOLD"

    def reposition(self, lat, lon, amsl, yaw_rad=NAN, speed=-1.0):
        yaw = "keep" if math.isnan(yaw_rad) else f"{math.degrees(yaw_rad):.1f}deg"
        self._log(f"COMMAND_INT MAV_CMD_DO_REPOSITION lat={lat:.7f} lon={lon:.7f} alt_amsl={amsl:.2f} "
                  f"yaw={yaw} speed={speed:g}")
        home_amsl = self.s.home_amsl
        self.s.lat, self.s.lon, self.s.alt_amsl = lat, lon, amsl
        self.s.rel_alt = amsl - home_amsl
        if not math.isnan(yaw_rad):
            self.s.heading = math.degrees(yaw_rad) % 360

    def orbit(self, lat, lon, amsl, radius_m, speed_ms):
        self._log(f"COMMAND_INT MAV_CMD_DO_ORBIT lat={lat:.7f} lon={lon:.7f} alt_amsl={amsl:.2f} radius={radius_m:.1f} speed={speed_ms:.2f}")
        north, east = ne_between(lat, lon, self.s.lat, self.s.lon)               # the vehicle ends up on the circle, where it was or just outside it
        d = math.hypot(north, east)
        if d < radius_m:
            k = radius_m / d if d > 1e-6 else 0.0
            n2, e2 = (north * k, east * k) if d > 1e-6 else (radius_m, 0.0)
            self.s.lat, self.s.lon = offset_latlon(lat, lon, n2, e2)
        self.s.alt_amsl, self.s.rel_alt = amsl, amsl - self.s.home_amsl
        self.s.mode = "POSCTL.ORBIT"

    def set_speed(self, mps):
        self._log(f"COMMAND_LONG MAV_CMD_DO_CHANGE_SPEED type=ground speed={mps:g}")
