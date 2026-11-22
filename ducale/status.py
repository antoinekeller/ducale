"""What the vehicle is doing, in words for the status bar: the flight mode (Position, Altitude, Hold, ...) and its status (Ready to fly, Flying, ...).

PX4 reports a mode as a main mode and a sub mode in its heartbeat (State.mode holds them as "POSCTL", "AUTO.HOLD", "POSCTL.ORBIT", ...), and the status as the MAVLink system
status of the heartbeat (State.mav_state) and the landed state of EXTENDED_SYS_STATE (State.landed_state). The words follow QGroundControl's: "Ready to fly" is a disarmed vehicle
that reports STANDBY (its pre-arm checks pass); "Not ready" is one that does not (no GPS fix, a sensor to calibrate...).
"""

MODES = {
    "MANUAL": "Manual", "ALTCTL": "Altitude", "POSCTL": "Position", "ACRO": "Acro", "OFFBOARD": "Offboard", "STABILIZED": "Stabilized",
    "POSCTL.ORBIT": "Orbit",
    "AUTO.READY": "Ready", "AUTO.TAKEOFF": "Takeoff", "AUTO.HOLD": "Hold", "AUTO.MISSION": "Mission", "AUTO.RTL": "Return",
    "AUTO.LAND": "Land", "AUTO.RTGS": "Return to GS", "AUTO.FOLLOW": "Follow", "AUTO.PRECLAND": "Precision land",
}

# MAVLink MAV_STATE and EXTENDED_SYS_STATE.landed_state
STANDBY, ACTIVE, CRITICAL, EMERGENCY = 3, 4, 5, 6
ON_GROUND, IN_AIR, TAKEOFF, LANDING = 1, 2, 3, 4


def mode_label(mode):
    """'AUTO.HOLD' -> 'Hold', 'POSCTL' -> 'Position'; a mode this does not know is shown as it is."""
    return MODES.get(mode, mode.capitalize() if mode.isalpha() else mode)


def status_label(state):
    """'Ready to fly', 'Not ready', 'Armed', 'Taking off', 'Flying', 'Landing', 'Failsafe' (a State), or 'Disarmed' when the vehicle does not say."""
    if state.armed:
        if state.mav_state in (CRITICAL, EMERGENCY):
            return "Failsafe"
        if state.landed_state == TAKEOFF:
            return "Taking off"
        if state.landed_state == LANDING:
            return "Landing"
        if state.landed_state == IN_AIR or (state.landed_state == 0 and state.airborne):
            return "Flying"
        return "Armed"
    if state.mav_state == STANDBY:
        return "Ready to fly"
    if state.mav_state >= 0:
        return "Not ready"                      # UNINIT, BOOT, CALIBRATING: pre-arm checks do not pass (yet)
    return "Disarmed"                           # an autopilot that does not report it


def label(state):
    """'Position · Ready to fly'. (A disarmed vehicle idling in PX4's Ready mode says no more than its status: just 'Ready to fly'.)"""
    mode = mode_label(state.mode)
    return status_label(state) if mode == "Ready" else f"{mode} · {status_label(state)}"
