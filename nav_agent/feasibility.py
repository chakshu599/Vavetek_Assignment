"""Proven-infeasibility checks. Only rigorous proofs return proven=True."""
import math

from .geometry import point_box_distance

TOL = 1e-6


def _point_invalid(p, c, label):
    for i in range(3):
        if p[i] < c["bounds_min"][i] - TOL or p[i] > c["bounds_max"][i] + TOL:
            return (f"{label} {list(p)} is outside bounds "
                    f"{list(c['bounds_min'])}..{list(c['bounds_max'])}")
    if p[2] > c["max_altitude"] + TOL:
        return (f"{label} {list(p)} violates altitude cap: "
                f"z={p[2]} > max_altitude={c['max_altitude']}")
    for obs in c.get("obstacles", []):
        d = point_box_distance(p, obs["min"], obs["max"])
        if d < c["clearance"] - TOL:
            return (f"{label} {list(p)} is {d:.3f} m from obstacle "
                    f"{obs.get('id')} (< clearance {c['clearance']} m)")
    return None


def check_feasibility(c):
    for label, pt in (("start", c["start"]), ("goal", c["goal"])):
        reason = _point_invalid(pt, c, label)
        if reason:
            return {"proven": True, "kind": "proven",
                    "code": "START_OR_GOAL_INVALID", "reason": reason}

    straight = math.dist(c["start"], c["goal"])
    if straight > c["max_distance"] + TOL:
        return {"proven": True, "kind": "proven", "code": "DISTANCE_LIMIT",
                "reason": (f"Straight-line start-goal distance {straight:.3f} m "
                           f"exceeds max_distance {c['max_distance']} m; every "
                           f"route is at least that long")}

    if c["clearance"] > 0:
        proved = _wall_check(c)
        if proved:
            return proved
    return {"proven": False, "kind": "budget_exhausted", "code": "OTHER",
            "reason": ("No proof of infeasibility: start and goal are valid, "
                       "the distance limit is not contradicted, and no single "
                       "obstacle inflated by the clearance forms a barrier "
                       "spanning the allowed cross-section between them")}


def _wall_check(c):
    # Separating axis a; obstacle must span the other two allowed axes
    # so that any path from start to goal crosses its slab within clearance.
    allowed_hi = list(c["bounds_max"])
    allowed_hi[2] = min(allowed_hi[2], c["max_altitude"])
    allowed_lo = list(c["bounds_min"])
    for obs in c.get("obstacles", []):
        for a in range(3):
            others = [i for i in range(3) if i != a]
            s_a, g_a = c["start"][a], c["goal"][a]
            lo_a, hi_a = obs["min"][a], obs["max"][a]
            between = ((s_a < lo_a and g_a > hi_a) or
                       (g_a < lo_a and s_a > hi_a))
            if not between:
                continue
            # Max yz-plane distance from allowed-rectangle corners to the
            # obstacle rectangle (convex fn -> maximum at a corner).
            max_corner = 0.0
            for vb in (allowed_lo[others[0]], allowed_hi[others[0]]):
                for vc in (allowed_lo[others[1]], allowed_hi[others[1]]):
                    d2 = 0.0
                    for v, o in ((vb, others[0]), (vc, others[1])):
                        if v < obs["min"][o]:
                            d2 += (obs["min"][o] - v) ** 2
                        elif v > obs["max"][o]:
                            d2 += (v - obs["max"][o]) ** 2
                    max_corner = max(max_corner, math.sqrt(d2))
            if max_corner < c["clearance"] - 1e-9:
                return {"proven": True, "kind": "proven",
                        "code": "WALL_SEPARATES_START_GOAL",
                        "reason": (
                            f"Obstacle {obs.get('id')} inflated by clearance "
                            f"{c['clearance']} m spans the whole allowed "
                            f"cross-section (every allowed point of the "
                            f"{'xyz'[a]}-slab {lo_a}..{hi_a} is within "
                            f"{max_corner:.3f} m < {c['clearance']} m of it, "
                            f"cross-section axes {'xyz'[others[0]]},{'xyz'[others[1]]}), "
                            f"so every start-to-goal path must violate clearance")}
    return None
