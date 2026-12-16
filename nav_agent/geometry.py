"""Deterministic 3D geometry helpers. No LLM involvement."""
import math


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def point_box_distance(p, lo, hi):
    d2 = 0.0
    for i in range(3):
        if p[i] < lo[i]:
            d = lo[i] - p[i]
        elif p[i] > hi[i]:
            d = p[i] - hi[i]
        else:
            d = 0.0
        d2 += d * d
    return math.sqrt(d2)


def segment_intersects_aabb(p, q, lo, hi):
    tmin, tmax = 0.0, 1.0
    for i in range(3):
        d = q[i] - p[i]
        if abs(d) < 1e-12:
            if p[i] < lo[i] or p[i] > hi[i]:
                return False
        else:
            t1 = (lo[i] - p[i]) / d
            t2 = (hi[i] - p[i]) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


def segment_box_distance(p, q, lo, hi):
    """Exact-enough minimum distance segment<->solid AABB.

    Distance from a point moving on the segment to a convex box is a convex
    function of the parameter t, so ternary search finds the global minimum.
    """
    if segment_intersects_aabb(p, q, lo, hi):
        return 0.0
    length = dist(p, q)
    if length < 1e-12:
        return point_box_distance(p, lo, hi)

    def f(t):
        pt = (p[0] + (q[0] - p[0]) * t,
              p[1] + (q[1] - p[1]) * t,
              p[2] + (q[2] - p[2]) * t)
        return point_box_distance(pt, lo, hi)

    a, b = 0.0, 1.0
    for _ in range(90):
        m1 = a + (b - a) / 3.0
        m2 = b - (b - a) / 3.0
        if f(m1) <= f(m2):
            b = m2
        else:
            a = m1
    t = (a + b) / 2.0
    return min(f(t), f(0.0), f(1.0))


def segment_clearance_at_least(p, q, obstacles, clearance):
    """True iff segment keeps >= clearance (tol 1e-6) from every obstacle.

    Fast path: segment outside the axis-expanded box is certainly at
    Euclidean distance >= clearance. Near a corner, fall back to exact.
    """
    for obs in obstacles:
        lo, hi = obs["min"], obs["max"]
        elo = [lo[i] - clearance for i in range(3)]
        ehi = [hi[i] + clearance for i in range(3)]
        if segment_intersects_aabb(p, q, elo, ehi):
            if segment_box_distance(p, q, lo, hi) < clearance - 1e-6:
                return False
    return True


def polyline_length(wps):
    return sum(dist(wps[i], wps[i + 1]) for i in range(len(wps) - 1))


def point_segment_distance(p, a, b):
    ab = [b[i] - a[i] for i in range(3)]
    denom = sum(x * x for x in ab)
    if denom < 1e-18:
        return dist(p, a)
    t = sum((p[i] - a[i]) * ab[i] for i in range(3)) / denom
    t = max(0.0, min(1.0, t))
    proj = [a[i] + ab[i] * t for i in range(3)]
    return dist(p, proj)


def point_polyline_distance(p, wps):
    if len(wps) == 1:
        return dist(p, wps[0])
    return min(point_segment_distance(p, wps[i], wps[i + 1])
               for i in range(len(wps) - 1))


def sample_polyline(wps, spacing=0.02):
    pts = []
    for i in range(len(wps) - 1):
        a, b = wps[i], wps[i + 1]
        seg_len = dist(a, b)
        steps = max(1, int(math.ceil(seg_len / spacing)))
        for s in range(steps):
            t = s / steps
            pts.append(tuple(a[d] + (b[d] - a[d]) * t for d in range(3)))
    if wps:
        pts.append(tuple(wps[-1]))
    return pts


def directed_hausdorff_sampled(a_wps, b_wps, spacing=0.02):
    """max over sampled points of A of (min distance to polyline B)."""
    best = 0.0
    for p in sample_polyline(a_wps, spacing):
        d = point_polyline_distance(p, b_wps)
        if d > best:
            best = d
    return best


def polylines_distinct(a_wps, b_wps, threshold=1.5):
    return (directed_hausdorff_sampled(a_wps, b_wps) >= threshold and
            directed_hausdorff_sampled(b_wps, a_wps) >= threshold)


def bounds_diagonal(bounds_min, bounds_max):
    return dist(bounds_min, bounds_max)


def simplify_collinear(wps, tol=1e-9):
    if len(wps) <= 2:
        return list(wps)
    out = [wps[0]]
    for i in range(1, len(wps) - 1):
        a, b, c = out[-1], wps[i], wps[i + 1]
        ab = [b[k] - a[k] for k in range(3)]
        ac = [c[k] - a[k] for k in range(3)]
        cross = (ab[1] * ac[2] - ab[2] * ac[1],
                 ab[2] * ac[0] - ab[0] * ac[2],
                 ab[0] * ac[1] - ab[1] * ac[0])
        cross_norm = math.sqrt(sum(x * x for x in cross))
        dot = sum(ab[k] * ac[k] for k in range(3))
        if cross_norm <= tol * max(1.0, math.sqrt(sum(x * x for x in ab)) *
                                    math.sqrt(sum(x * x for x in ac))) and dot > 0:
            continue
        out.append(b)
    out.append(wps[-1])
    return out
