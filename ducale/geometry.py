"""Flat-earth geometry for short distances (fine at the km scale), in metres and degrees."""
import math

NAN = float("nan")
EARTH_R = 6378137.0


def offset_latlon(lat, lon, north, east):
    dlat = math.degrees(north / EARTH_R)
    dlon = math.degrees(east / (EARTH_R * math.cos(math.radians(lat))))
    return lat + dlat, lon + dlon


def ne_between(lat0, lon0, lat, lon):
    """North/east metres from (lat0, lon0) to (lat, lon); fine at the km scale."""
    north = math.radians(lat - lat0) * EARTH_R
    east = math.radians(lon - lon0) * EARTH_R * math.cos(math.radians(lat0))
    return north, east


def body_to_ne(forward, right, heading_deg):
    h = math.radians(heading_deg)
    return (forward * math.cos(h) - right * math.sin(h),
            forward * math.sin(h) + right * math.cos(h))


def angle_diff(a, b):
    """Smallest absolute difference between two headings, degrees."""
    return abs((a - b + 180) % 360 - 180)
