"""Pieces several test files need: a vehicle state in the air, and a model that always answers the same."""
from ducale.devices.link import State


def flying_state(heading=0.0, lat=47.0, lon=8.0, alt_amsl=500.0, rel_alt=10.0, **kw):
    """Armed, in the air, GPS 3D fix with 12 satellites, battery 90 %, in AUTO.HOLD, home at (lat, lon). `kw` overrides any State field (and wins over the defaults)."""
    fields = dict(lat=lat, lon=lon, alt_amsl=alt_amsl, rel_alt=rel_alt, heading=heading, armed=True, airborne=True, gps_fix=3, sats=12,
                  battery_pct=90, home_lat=lat, home_lon=lon, mode="AUTO.HOLD")
    fields.update(kw)
    return State(**fields)


class FixedModel:
    """Stands in for the Qwen model: `translate` returns the text it was given, whatever it is asked."""

    def __init__(self, text):
        self.text = text

    def translate(self, _):
        return self.text
