"""The ducale core offline: command language, safety gate and executor on a simulated vehicle and camera
(ducale/). No Jetson, no PX4 and no model needed."""
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from ducale.devices.camera import DryRunCamera
from ducale.errors import ExecError, LinkError
from ducale.executor import Executor
from ducale.geo.geometry import body_to_ne, ne_between, offset_latlon
from ducale.commands import decode, encode, validate_calls
from ducale.devices.link import DryRunLink, NoLink
from ducale.safety import Limits, check_plan


def c(fn, **args):
    return {"fn": fn, "args": args}


def flying(heading=0.0, rel_alt=10.0):
    link = DryRunLink(echo=False)
    link.s.armed = link.s.airborne = True
    link.s.rel_alt, link.s.alt_amsl, link.s.heading = rel_alt, link.s.alt_amsl + rel_alt, heading
    return link


def dist(link, ref):
    return ne_between(ref.lat, ref.lon, link.s.lat, link.s.lon)


class DroneChat(unittest.TestCase):
    def test_geometry(self):
        n, e = body_to_ne(10, 0, 90)           # facing east: forward is east
        assert abs(n) < 1e-9 and abs(e - 10) < 1e-9
        n, e = body_to_ne(0, 10, 0)            # facing north: right is east
        assert abs(n) < 1e-9 and abs(e - 10) < 1e-9
        lat, lon = offset_latlon(47.0, 8.0, 100, 50)
        n, e = ne_between(47.0, 8.0, lat, lon)
        assert abs(n - 100) < 0.01 and abs(e - 50) < 0.01

    def test_move_directions(self):
        for heading, call, expect in [(0, c("move_relative", forward_m=10, right_m=0, up_m=0), (10, 0)),
                                      (90, c("move_relative", forward_m=10, right_m=0, up_m=0), (0, 10)),
                                      (0, c("move_relative", forward_m=0, right_m=-5, up_m=0), (0, -5)),
                                      (180, c("move_relative", forward_m=-4, right_m=0, up_m=0), (4, 0))]:
            link = flying(heading)
            start = link.state()
            Executor(link).run(call)
            n, e = dist(link, start)
            assert abs(n - expect[0]) < 0.05 and abs(e - expect[1]) < 0.05, (heading, call, n, e)

    def test_up_down_and_altitude(self):
        link = flying(rel_alt=10)
        ex = Executor(link)
        ex.run(c("move_relative", forward_m=0, right_m=0, up_m=-4))
        assert abs(link.s.rel_alt - 6) < 1e-6
        ex.run(c("set_altitude", alt_m=25))
        assert abs(link.s.rel_alt - 25) < 1e-6

    def test_rotate(self):
        link = flying(heading=350)
        ex = Executor(link)
        ex.run(c("rotate", yaw_deg=30, mode="relative"))
        assert abs(link.s.heading - 20) < 0.01, link.s.heading
        ex.run(c("rotate", yaw_deg=270, mode="absolute"))
        assert abs(link.s.heading - 270) < 0.01
        ex.run(c("rotate", yaw_deg=-90, mode="relative"))
        assert abs(link.s.heading - 180) < 0.01

    def test_takeoff_land_chain(self):
        link = DryRunLink(echo=False)
        ex = Executor(link)
        ex.run(c("takeoff", alt_m=15))
        assert link.s.armed and link.s.airborne and abs(link.s.rel_alt - 15) < 1e-6
        assert "MAV_CMD_COMPONENT_ARM_DISARM" in link.sent[0]  # arms itself first
        ex.run(c("land"))
        assert not link.s.armed and not link.s.airborne

    def test_takeoff_default_altitude(self):
        link = DryRunLink(echo=False)
        link.s.takeoff_alt = 3.0                      # what the autopilot reports as MIS_TAKEOFF_ALT
        assert check_plan([c("takeoff", alt_m=None)], link.state(), Limits()) == []
        Executor(link).run(c("takeoff", alt_m=None))
        assert link.s.airborne and abs(link.s.rel_alt - 3.0) < 1e-6

    def test_goto_gps_alt_keep(self):
        link = flying(rel_alt=12)
        Executor(link).run(c("goto_gps", lat=47.3978, lon=8.5457, alt_m=None))
        assert abs(link.s.rel_alt - 12) < 1e-6 and abs(link.s.lat - 47.3978) < 1e-9

    def test_query(self):
        link = flying(heading=90)
        ex = Executor(link)
        assert "47.397742" in ex.run(c("query", what="gps"))
        assert "10.0 m above home" in ex.run(c("query", what="altitude"))
        assert "E" in ex.run(c("query", what="heading"))
        assert ex.run(c("query", what="armed")) == "armed"

    def test_safety_rejects(self):
        lim = Limits()
        ground, air = DryRunLink(echo=False).state(), flying().state()
        bad = [
            (ground, [c("move_relative", forward_m=5, right_m=0, up_m=0)]),           # not flying
            (air, [c("takeoff", alt_m=10)]),                                          # already flying
            (air, [c("disarm")]),                                                     # never in flight
            (air, [c("set_speed", mps=50)]),
            (air, [c("query", what="gps")] * 11),                                     # too many steps
        ]
        for st, calls in bad:
            assert check_plan(calls, st, lim), calls
        # no distance or altitude limit: a long move is fine
        hop = c("move_relative", forward_m=500, right_m=0, up_m=0)
        assert not check_plan([hop, hop], air, lim)
        # no GPS fix blocks motion but not queries
        nofix = flying().state()
        nofix.gps_fix = 0
        assert check_plan([hop], nofix, lim)
        assert not check_plan([c("query", what="battery")], nofix, lim)

    def test_safety_accepts_chain(self):
        ground = DryRunLink(echo=False).state()
        plan = [c("takeoff", alt_m=10), c("move_relative", forward_m=20, right_m=0, up_m=0),
                c("rotate", yaw_deg=90, mode="relative"), c("rtl")]
        assert check_plan(plan, ground, Limits()) == []
        assert check_plan([c("land")], ground, Limits())  # nothing to land

    def test_compact_roundtrip(self):
        calls = [c("takeoff", alt_m=15), c("takeoff", alt_m=None), c("move_relative", forward_m=-3.05, right_m=0, up_m=2.5),
                 c("goto_gps", lat=47.39777, lon=-8.5, alt_m=None), c("goto_gps", lat=1.5, lon=2.5, alt_m=20),
                 c("rotate", yaw_deg=-90, mode="relative"), c("rotate", yaw_deg=270, mode="absolute"),
                 c("set_altitude", alt_m=30), c("set_speed", mps=2.78), c("query", what="home_distance"),
                 c("disarm"), c("land"), c("clarify", reason="missing_angle"), c("refuse", reason="safety_override")]
        text = encode(calls)
        assert decode(text) == {"calls": calls} and not validate_calls(decode(text))
        assert decode("takeoff;mv 5 0 0")["calls"][0] == c("takeoff", alt_m=None)
        assert encode(decode("takeoff 15;mv 10 0 0;rot -90")["calls"]) == "takeoff 15;mv 10 0 0;rot -90"
        cam = [c("zoom", level=1), c("zoom", level=2.5), c("zoom_on", target="the red car"), c("clarify", reason="missing_zoom")]
        assert encode(cam) == "zoom 1;zoom 2.5;zoomon the red car;ask zoom" and decode(encode(cam)) == {"calls": cam}
        for bad in ["zoom", "zoomon", "zoom 1 2", "fly 3", "mv 1 2", "takeoff x", "", "arm;;land", "q", "ask nothing", "arm 1", "takeoff 1 2"]:
            try:
                decode(bad)
            except ValueError:
                continue
            raise AssertionError(f"accepted {bad!r}")

    def test_camera_calls(self):
        cam = DryRunCamera()
        link = DryRunLink(echo=False)                      # on the ground, no GPS check for camera-only plans
        ex = Executor(link, cam)
        assert check_plan([c("zoom", level=2), c("zoom_on", target="the shoes")], link.state(), Limits()) == []
        assert "zoom x2" in ex.run(c("zoom", level=2)) and cam.last_curl.endswith("/view -d '{\"zoom\":2}'")
        assert ex.run(c("zoom", level=2.5)).startswith("zoom x2.5") and '"zoom":2.5' in cam.last_curl
        out = ex.run(c("zoom_on", target="the shoes"))
        assert "dry run" in out and "/view -d" in cam.last_curl      # the plan's last step, the zoom (encode and detect came before)
        try:
            Executor(link).run(c("zoom", level=1))
        except ExecError:
            pass
        else:
            raise AssertionError("ran a camera call without a camera")

    def test_asking_the_vlm_a_question(self):
        cam = DryRunCamera()
        link = DryRunLink(echo=False)
        ex = Executor(link, cam)
        for q in ("describe the scene", "what is the man doing?", "how many red cars are there", "what does the sign say: STOP"):
            assert check_plan([c("ask_vlm", question=q)], link.state(), Limits()) == [], q       # camera only: no vehicle, no GPS
        out = ex.run(c("ask_vlm", question="what is the man doing"))
        assert "dry run" in out and cam.last_curl == "curl -X POST http://127.0.0.1:8080/vlm/query -d '{\"question\":\"what is the man doing\",\"source\":\"view\"}'"
        for q in ("", "x" * 301, "a; takeoff", "line\nbreak", "?what"):
            assert check_plan([c("ask_vlm", question=q)], link.state(), Limits()), q
        try:
            Executor(link).run(c("ask_vlm", question="describe the scene"))
        except ExecError:
            pass
        else:
            raise AssertionError("asked the VLM without a camera")

    def test_only_a_dry_run_shows_the_curl_line(self):
        from ducale.devices.camera import Camera
        class Real(Camera):
            def set_zoom(self, level):
                self.last_curl = "curl ..."
                return float(level)
            def query(self, question):
                self.last_curl = "curl ..."
                return {"answer": "A table.", "timings_s": {"encode": 1.8, "query": 1.1, "total": 3.1}}
        real, dry = Real(), DryRunCamera()
        assert Executor(DryRunLink(echo=False), real).run(c("zoom", level=2)) == "zoom x2"
        assert "$ curl" in Executor(DryRunLink(echo=False), dry).run(c("zoom", level=2))
        out = Executor(DryRunLink(echo=False), real).run(c("ask_vlm", question="describe"))
        assert "curl" not in out and out.split("\n")[0] == "A table.", out

    def test_the_vlm_answer_shows_where_the_time_went(self):
        class Cam(DryRunCamera):
            def query(self, question):
                self.last_curl = "curl ..."
                return {"answer": "A table.", "timings_s": {"snapshot": 0.12, "encode": 1.84, "query": 1.06, "total": 3.1}}
        out = Executor(DryRunLink(echo=False), Cam()).run(c("ask_vlm", question="describe the scene"))
        assert out.split("\n")[0] == "A table."
        assert out.split("\n")[1].strip() == "encode 1.8 s · query 1.1 s · total 3.1 s", out
        assert out.split("\n")[2].strip() == "$ curl ..."

        class Old(DryRunCamera):                  # an older API without timings: as before
            def query(self, question):
                self.last_curl = "curl ..."
                return {"answer": "A table."}
        assert Executor(DryRunLink(echo=False), Old()).run(c("ask_vlm", question="x")) == "A table.\n      $ curl ..."

    def test_camera_safety(self):
        st, lim = DryRunLink(echo=False).state(), Limits()
        for calls in [[c("zoom", level=7)], [c("zoom", level=0.5)], [c("zoom_on", target="")],
                      [c("zoom_on", target="the car; rm -rf /")], [c("zoom_on", target="x" * 101)],
                      [c("zoom", level=2), c("move_relative", forward_m=5, right_m=0, up_m=0)]]:  # grounded: move rejected
            assert check_plan(calls, st, lim), calls
        assert not check_plan([c("zoom", level=6), c("zoom", level=1), c("zoom_on", target="the red car")], st, lim)
        assert not check_plan([c("zoom_on", target="l'arbre")], st, lim)
        for target in ("the USB", "Eiffel tower", "red 2CV", "the café", "a USB-C cable"):          # any casing, digits, accents
            assert not check_plan([c("zoom_on", target=target)], st, lim), target
        for target in ('say "hi"', "a\\b", "line\nbreak", "-x", "_x"):
            assert check_plan([c("zoom_on", target=target)], st, lim), target
        nofix = DryRunLink(echo=False).state()
        nofix.gps_fix = 0                                   # the camera does not need GPS
        assert not check_plan([c("zoom", level=3)], nofix, lim)

    def test_no_drone(self):
        link = NoLink()
        assert not link.connected and link.state().gps_fix == 0
        cam = DryRunCamera()
        assert "zoom x2" in Executor(link, cam).run(c("zoom", level=2))        # camera works without a vehicle
        for fn in (lambda: link.arm(True), lambda: link.takeoff(10.0), lambda: link.land()):
            try:
                fn()
            except LinkError:
                continue
            raise AssertionError("a vehicle command succeeded without a drone")
        link.hold()                                                            # Ctrl-C handler must not raise


class MovedText(unittest.TestCase):
    def test_a_move_is_told_in_words(self):
        from ducale.tools.flight import moved_text
        self.assertEqual(moved_text(-50, 0, 0), "backwards 50 m")
        self.assertEqual(moved_text(0, -10, 0), "left 10 m")
        self.assertEqual(moved_text(10, 0, 5), "forward 10 m and up 5 m")
        self.assertEqual(moved_text(10, 3, -2), "forward 10 m, right 3 m and down 2 m")
        self.assertEqual(moved_text(0, 0, 0.5), "up 0.5 m")


if __name__ == "__main__":
    unittest.main()
