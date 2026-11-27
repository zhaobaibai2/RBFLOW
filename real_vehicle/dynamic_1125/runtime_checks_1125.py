"""Small ROS-independent input guards shared by preflight and the online node."""
import math

SCHEMA = "autodrive_source_health_v1"


def timestamp_fresh(stamp, now, max_age_s=0.35):
    return (isinstance(stamp, (int, float)) and math.isfinite(stamp)
            and stamp > 0 and -0.05 <= now - stamp <= max_age_s)


def path_valid(values, min_points=10):
    if len(values) < min_points * 2 or len(values) % 2:
        return False
    if not all(math.isfinite(float(v)) for v in values):
        return False
    # A repeated point is not a usable reference trajectory.
    r0, f0 = float(values[0]), float(values[1])
    return any(math.hypot(float(values[i]) - r0, float(values[i + 1]) - f0) > 0.1
               for i in range(2, len(values), 2))


def health_errors(ori, fusion, now, max_age_s=0.35):
    errors = []
    for name, payload in (("car_ori", ori), ("fusion", fusion)):
        if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
            errors.append(name + ": health missing or invalid")
            continue
        if not timestamp_fresh(payload.get("stamp"), now, max_age_s):
            errors.append(name + ": health stamp stale")
        if name == "car_ori":
            if payload.get("verified") is not True or not timestamp_fresh(payload.get("source_stamp"), now, max_age_s):
                errors.append("car_ori: ECU source stale or unverified")
        else:
            for block in ("ego", "path", "rays"):
                if (payload.get(block + "_chain_verified") is not True
                        or not timestamp_fresh(payload.get(block + "_source_stamp"), now, max_age_s)):
                    errors.append("fusion: " + block + " source stale or unverified")
    return errors
