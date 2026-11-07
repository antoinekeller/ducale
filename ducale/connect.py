"""Finding what is connected, quickly: a PX4 on a MAVLink address and the camera API, probed in parallel.

`ducale` asks nothing from the user: it listens for a PX4 heartbeat on the candidate addresses and asks the candidate camera
addresses for their view, all at once, and uses what answers. The terminal UI keeps calling these while something is
missing (and notices a vehicle that goes quiet), so the simulator or the Jetson can be started after ducale.
"""
import threading

from .camera import Camera
from .link import MavLink

DEFAULT_MAVLINK = ["udpin:0.0.0.0:14540"]               # PX4 SITL's onboard port; the Jetson's launcher sets tcp:127.0.0.1:5760
DEFAULT_CAMERAS = ["http://127.0.0.1:8080",             # on the Jetson itself
                   "http://192.168.55.1:8080",          # the Jetson over USB
                   "http://10.42.0.1:8080"]             # the Jetson's hotspot


def _first_in_order(results, candidates):
    for c in candidates:
        if results.get(c) is not None:
            return results[c]
    return None


def find_drone(candidates, seconds, make=MavLink):
    """The connected link of the first candidate (in the given order) on which a PX4 answers, else None.

    Returns (link, problems): problems maps each candidate that failed to why, for the ones worth telling the user about
    (an address already in use, no position estimate yet). Probes run in parallel and cost about `seconds` at most when
    nobody answers; a candidate that connects takes a little longer to finish the connection."""
    results, problems = {}, {}

    def probe(conn):
        try:
            results[conn] = make(conn, timeout=seconds)
        except Exception as e:                     # LinkError: no heartbeat; OSError: port busy; ImportError: no pymavlink
            problems[conn] = str(e)

    threads = [threading.Thread(target=probe, args=(c,), daemon=True) for c in candidates]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    chosen = _first_in_order(results, candidates)
    for link in results.values():                  # two answered: keep the first, let the other go
        if link is not chosen and hasattr(link, "close"):
            link.close()
    return chosen, problems


def find_camera(candidates, seconds, make=Camera):
    """The first candidate camera API that answers within `seconds`, else None. Probes run in parallel."""
    results = {}

    def probe(url):
        cam = make(url)
        if cam.reachable(seconds):
            results[url] = cam

    threads = [threading.Thread(target=probe, args=(c,), daemon=True) for c in candidates]
    for t in threads:
        t.start()
    for t in threads:
        t.join(seconds + 1.0)
    return _first_in_order(results, candidates)


def describe_connections(link, camera, dry_run=False):
    """One line for the banner and the header: what ducale is connected to."""
    if dry_run:
        return "dry-run" + ("" if camera is not None else ", no camera")
    drone = link.conn if getattr(link, "connected", True) and getattr(link, "conn", None) else "none"
    return f"drone: {drone}, camera API: {camera.url if camera is not None else 'none'}"
