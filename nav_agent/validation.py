"""Route validation, metrics, distinctness and ranking (deterministic)."""
import functools

from .geometry import (bounds_diagonal, directed_hausdorff_sampled,
                       polyline_length, segment_box_distance)

TOL = 1e-6
CHECK_ORDER = ["obstacle_clearance", "bounds", "altitude", "distance"]


def validate_waypoints(wps, c):
    """c: constraints dict. Returns dict with raw (unrounded) metrics."""
    failed = []
    structure_ok = True
    if not (2 <= len(wps) <= 30):
        structure_ok = False
    if len(wps) >= 2:
        if any(abs(float(wps[0][i]) - float(c["start"][i])) > 1e-9 for i in range(3)):
            structure_ok = False
        if any(abs(float(wps[-1][i]) - float(c["goal"][i])) > 1e-9 for i in range(3)):
            structure_ok = False
    else:
        structure_ok = False

    bounds_fail = altitude_fail = clearance_fail = False
    for p in wps:
        for i in range(3):
            if p[i] < c["bounds_min"][i] - 1e-9 or p[i] > c["bounds_max"][i] + 1e-9:
                bounds_fail = True
        if p[2] > c["max_altitude"] + TOL:
            altitude_fail = True

    length = polyline_length(wps) if len(wps) >= 2 else 0.0
    min_clear = None
    for obs in c.get("obstacles", []):
        for i in range(len(wps) - 1):
            d = segment_box_distance(wps[i], wps[i + 1], obs["min"], obs["max"])
            if min_clear is None or d < min_clear:
                min_clear = d
            if d < c["clearance"] - TOL:
                clearance_fail = True
    if min_clear is None:
        min_clear = bounds_diagonal(c["bounds_min"], c["bounds_max"])

    if clearance_fail:
        failed.append("obstacle_clearance")
    if bounds_fail or not structure_ok:
        failed.append("bounds")
    if altitude_fail:
        failed.append("altitude")
    if length > c["max_distance"] + TOL:
        failed.append("distance")
    return {"valid": not failed, "failed_checks": failed,
            "length_m": length, "min_clearance_m": min_clear}


def _cmp_shortest(a, b):
    if abs(a["length_m"] - b["length_m"]) > 0.001:
        return -1 if a["length_m"] < b["length_m"] else 1
    if abs(a["min_clearance_m"] - b["min_clearance_m"]) > 0.001:
        return -1 if a["min_clearance_m"] > b["min_clearance_m"] else 1
    if len(a["waypoints"]) != len(b["waypoints"]):
        return -1 if len(a["waypoints"]) < len(b["waypoints"]) else 1
    aw = [x for p in a["waypoints"] for x in p]
    bw = [x for p in b["waypoints"] for x in p]
    return -1 if aw < bw else (1 if aw > bw else 0)


def _cmp_clearance(a, b):
    if abs(a["min_clearance_m"] - b["min_clearance_m"]) > 0.001:
        return -1 if a["min_clearance_m"] > b["min_clearance_m"] else 1
    if abs(a["length_m"] - b["length_m"]) > 0.001:
        return -1 if a["length_m"] < b["length_m"] else 1
    if len(a["waypoints"]) != len(b["waypoints"]):
        return -1 if len(a["waypoints"]) < len(b["waypoints"]) else 1
    aw = [x for p in a["waypoints"] for x in p]
    bw = [x for p in b["waypoints"] for x in p]
    return -1 if aw < bw else (1 if aw > bw else 0)


def rank_candidates(candidates, preference):
    key = _cmp_clearance if preference == "clearance" else _cmp_shortest
    return sorted(candidates, key=functools.cmp_to_key(key))


def _distinct(a, b, threshold):
    return (directed_hausdorff_sampled(a, b) >= threshold and
            directed_hausdorff_sampled(b, a) >= threshold)


def select_distinct(ranked, thresholds=(1.6, 1.505), initial=()):
    """Greedy selection in ranked order; stricter margin first, then relax
    by trying to add remaining candidates without dropping selected ones."""
    selected = list(initial)
    for thr in thresholds:
        for cand in ranked:
            if len(selected) >= 3:
                return selected
            if cand in selected:
                continue
            if all(_distinct(cand["waypoints"], s["waypoints"], thr)
                   for s in selected):
                selected.append(cand)
    return selected
