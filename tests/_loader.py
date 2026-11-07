"""Load platform/jetson/services/video-streaming/video-rtsp.py without a camera or the RTSP bindings.
Returns None if PyGObject/GStreamer are not installed (tests then skip)."""
import importlib.util
import os
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
_module = None
_failed = None


def load_video_rtsp():
    global _module, _failed
    if _module is not None or _failed is not None:
        return _module
    try:
        import gi
        real_require = gi.require_version
        gi.require_version = lambda ns, v: None if ns == "GstRtspServer" else real_require(ns, v)
        import gi.repository
        gi.repository.GstRtspServer = types.SimpleNamespace(
            RTSPMediaFactory=object, RTSPSuspendMode=None, RTSPServer=object)
        os.environ["VIEW_API_PORT"] = "0"
        spec = importlib.util.spec_from_file_location(
            "video_rtsp", os.path.join(_HERE, "..", "platform", "jetson", "services", "video-streaming", "video-rtsp.py"))
        _module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_module)
    except Exception as e:              # pragma: no cover
        _failed = e
    return _module
