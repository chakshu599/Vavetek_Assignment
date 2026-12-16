"""Deterministic route generation: direct, visibility graph and grid A*.

The LLM/agent chooses a strategy; this code computes the actual waypoints.
Candidates are unvalidated here (the agent validates every one).
"""
import heapq
import math

from .geometry import (dist, point_box_distance, point_polyline_distance,
                       polyline_length, segment_clearance_at_least,
                       segment_intersects_aabb, simplify_collinear)
from .validation import rank_candidates, select_distinct, validate_waypoints

_OFFSETS26 = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
              for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]


class RouteGenerator:
    def __init__(self, constraints):
        self.c = constraints
        self._grid = None
        self._vis = None
        self._endpoint_cache = {}

    # ------------------------------------------------------------ public
    def generate(self, strategy="all", seed_variant=0):
        s = (strategy or "all").lower()
        candidates, failures = [], []

        def add_source(name, fn):
            try:
                result = fn() or []
                for path in result:
                    if path and len(path) >= 2:
                        candidates.append([tuple(float(x) for x in p) for p in path])
            except Exception as exc:
                failures.append({"source": name, "error": str(exc)})

        start, goal = tuple(self.c["start"]), tuple(self.c["goal"])
        known = {"direct", "visibility", "grid", "clearance", "north",
                 "south", "over", "under", "gap", "penalty", "grid_via",
                 "z_variants", "perturbation", "all"}
        if s not in known:
            failures.append({"source": "strategy",
                             "error": f"unknown strategy {strategy!r}; treated as all"})
            s = "all"

        if s == "direct":
            add_source("direct", lambda: [[start, goal]])
        elif s == "visibility":
            add_source("visibility", lambda: self._visibility_candidates(8))
        elif s == "grid":
            add_source("grid", lambda: self._grid_ensemble())
        elif s == "clearance":
            add_source("grid_clearance", lambda: self._grid_clearance_candidates())
        elif s in ("north", "south", "over", "under", "gap"):
            add_source("visibility_" + s, lambda: self._visibility_filtered(s))
            add_source("grid_via_" + s, lambda: self._grid_via_candidates(s))
        elif s == "penalty":
            add_source("grid_penalty", lambda: self._grid_penalty_candidates(2))
        elif s == "grid_via":
            add_source("grid_via", lambda: self._grid_via_candidates(None, limit=8))
        elif s == "z_variants":
            add_source("z_variants", lambda: self._z_variant_candidates())
        elif s == "perturbation":
            add_source("visibility", lambda: self._visibility_candidates(6))
            add_source("grid_penalty", lambda: self._grid_penalty_candidates(
                2, strength=3.0 + float(seed_variant or 0)))
            add_source("grid_clearance", lambda: self._grid_clearance_candidates())
        else:
            self._generate_all(add_source, start, goal)

        out, seen = [], set()
        for cand in candidates:
            key = tuple(tuple(round(x, 3) for x in p) for p in cand)
            if key in seen or len(cand) > 30:
                continue
            seen.add(key)
            out.append(cand)
            if len(out) >= 16:
                break
        return {"candidates": out, "failures": failures}

    def _generate_all(self, add_source, start, goal):
        add_source("direct", lambda: [[start, goal]])
        add_source("visibility", lambda: self._visibility_candidates(6))
        add_source("grid_pure", lambda: self._one_grid("shortest"))
        add_source("grid_clearance", lambda: self._one_grid("clearance"))
        add_source("grid_penalty", lambda: self._grid_penalty_candidates(1))
        try:
            valid = []
            # Recompute from the candidate list collected so far via closure
            # is not accessible; distinctness gate uses grid/visibility
            # presence heuristic instead (cheap): if we found any grid or
            # visibility path, also try corridor vias in this same attempt.
            valid = self._visibility_candidates(1) or self._one_grid("shortest")
            if valid:
                add_source("grid_via", lambda: self._grid_via_candidates(None, limit=6))
        except Exception:
            pass

    # ------------------------------------------------------------ helpers
    def _clip(self, p):
        lo, hi = self.c["bounds_min"], self.c["bounds_max"]
        zhi = min(hi[2], self.c["max_altitude"])
        return (min(max(p[0], lo[0]), hi[0]),
                min(max(p[1], lo[1]), hi[1]),
                min(max(p[2], lo[2]), zhi))

    def _point_ok(self, p, extra=0.05):
        c = self.c
        for i in range(3):
            if p[i] < c["bounds_min"][i] - 1e-9 or p[i] > c["bounds_max"][i] + 1e-9:
                return False
        if p[2] > c["max_altitude"] + 1e-9:
            return False
        for obs in c.get("obstacles", []):
            if point_box_distance(p, obs["min"], obs["max"]) < c["clearance"] + extra - 1e-9:
                return False
        return True

    # ------------------------------------------------------------ visibility
    def _build_visibility(self):
        if self._vis is not None:
            return self._vis
        c = self.c
        start, goal = tuple(c["start"]), tuple(c["goal"])
        nodes = [start, goal]
        seen = {tuple(round(x, 3) for x in start), tuple(round(x, 3) for x in goal)}
        margin = c["clearance"] + 0.25

        def try_add(p):
            p = self._clip(p)
            key = tuple(round(x, 3) for x in p)
            if key in seen:
                return
            if self._point_ok(p):
                seen.add(key)
                nodes.append(p)

        for obs in c.get("obstacles", []):
            lo, hi = obs["min"], obs["max"]
            elo = [lo[i] - margin for i in range(3)]
            ehi = [hi[i] + margin for i in range(3)]
            ctr = [(lo[i] + hi[i]) / 2.0 for i in range(3)]
            for mask in range(8):
                try_add(tuple(ehi[i] if (mask >> i) & 1 else elo[i] for i in range(3)))
            for axis in range(3):
                for side in (elo[axis], ehi[axis]):
                    p = list(ctr)
                    p[axis] = side
                    try_add(tuple(p))
            for a in range(3):
                for b in range(a + 1, 3):
                    third = 3 - a - b
                    for va in (elo[a], ehi[a]):
                        for vb in (elo[b], ehi[b]):
                            p = list(ctr)
                            p[a], p[b] = va, vb
                            try_add(tuple(p))

        adj = [[] for _ in nodes]
        exp = c["clearance"] + 0.15
        expanded = [([o["min"][i] - exp for i in range(3)],
                     [o["max"][i] + exp for i in range(3)])
                    for o in c.get("obstacles", [])]
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                blocked = any(segment_intersects_aabb(nodes[i], nodes[j], elo, ehi)
                              for elo, ehi in expanded)
                if not blocked:
                    w = dist(nodes[i], nodes[j])
                    adj[i].append((j, w))
                    adj[j].append((i, w))

        def dijkstra(src):
            d = {src: 0.0}
            parent = {}
            heap = [(0.0, src)]
            while heap:
                du, u = heapq.heappop(heap)
                if du > d.get(u, math.inf):
                    continue
                for v, w in adj[u]:
                    nd = du + w
                    if nd < d.get(v, math.inf) - 1e-12:
                        d[v] = nd
                        parent[v] = u
                        heapq.heappush(heap, (nd, v))
            return d, parent

        self._vis = (nodes, dijkstra)
        return self._vis

    def _visibility_candidates(self, limit):
        nodes, dijkstra = self._build_visibility()
        ds, ps = dijkstra(0)
        dg, pg = dijkstra(1)
        if 1 not in ds:
            return []

        def path_from(parent, src, dst):
            path = [dst]
            while path[-1] != src:
                path.append(parent[path[-1]])
            return list(reversed(path))

        def to_coords(idxs):
            return simplify_collinear([nodes[i] for i in idxs])

        out = [to_coords(path_from(ps, 0, 1))]
        vias = []
        for v in range(2, len(nodes)):
            if v in ds and v in dg:
                vias.append((ds[v] + dg[v], v))
        for _, v in sorted(vias)[:limit]:
            left = path_from(ps, 0, v)
            right = path_from(pg, 1, v)
            idxs = left + list(reversed(right))[1:]
            out.append(to_coords(idxs))
        return out

    def _visibility_filtered(self, kind):
        paths = self._visibility_candidates(12)
        obs = self.c.get("obstacles", [])
        cl = self.c["clearance"]
        start, goal = tuple(self.c["start"]), tuple(self.c["goal"])

        def interior(path):
            return [p for p in path if p != start and p != goal]

        def pred(p):
            if kind == "north":
                return any(p[1] >= o["max"][1] + cl - 1e-9 for o in obs)
            if kind == "south":
                return any(p[1] <= o["min"][1] - cl + 1e-9 for o in obs)
            if kind == "over":
                return any(p[2] >= o["max"][2] + cl - 1e-9 for o in obs)
            if kind == "under":
                return any(p[2] <= o["min"][2] - cl + 1e-9 for o in obs)
            if kind == "gap":
                return any(o["min"][1] - cl - 1e-9 <= p[1] <= o["max"][1] + cl + 1e-9
                           for o in obs) and len(obs) >= 2
            return True

        return [p for p in paths if any(pred(x) for x in interior(p))][:3]

    # ------------------------------------------------------------ grid
    def _build_grid(self):
        if self._grid is not None:
            return self._grid
        c = self.c
        spans = [c["bounds_max"][i] - c["bounds_min"][i] for i in range(3)]
        step = 0.5 if max(spans) <= 20 else (1.0 if max(spans) <= 40 else 2.0)
        axes = []
        for i in range(3):
            lo = c["bounds_min"][i]
            hi = c["bounds_max"][i] if i < 2 else min(c["bounds_max"][i],
                                                     c["max_altitude"])
            vals = []
            if hi >= lo - 1e-9:
                v = lo
                while v < hi - 1e-9:
                    vals.append(round(v, 6))
                    v += step
                vals.append(round(hi, 6))
            axes.append(vals)
        coords, index, pt_clear = [], {}, []
        for ix, x in enumerate(axes[0]):
            for iy, y in enumerate(axes[1]):
                for iz, z in enumerate(axes[2]):
                    p = (x, y, z)
                    dmin = math.inf
                    ok = True
                    for obs in c.get("obstacles", []):
                        d = point_box_distance(p, obs["min"], obs["max"])
                        dmin = min(dmin, d)
                        if d < c["clearance"] - 1e-9:
                            ok = False
                    if ok:
                        index[(ix, iy, iz)] = len(coords)
                        coords.append(p)
                        pt_clear.append(dmin)
        coord_to_idx = {p: i for i, p in enumerate(coords)}
        self._grid = {"step": step, "axes": axes, "coords": coords,
                      "index": index, "pt_clear": pt_clear,
                      "coord_to_idx": coord_to_idx}
        return self._grid

    def _endpoint_connections(self, pt):
        pt = tuple(float(x) for x in pt)
        if pt in self._endpoint_cache:
            return self._endpoint_cache[pt]
        g = self._build_grid()
        coords = g["coords"]
        out = []
        if pt in g["coord_to_idx"]:
            out = [(g["coord_to_idx"][pt], 0.0)]
        else:
            max_dist = max(1.6, g["step"] * 3.2)
            cands = sorted((dist(pt, p), i) for i, p in enumerate(coords))
            for d, i in cands:
                if d > max_dist or len(out) >= 40:
                    break
                if segment_clearance_at_least(pt, coords[i],
                                               self.c.get("obstacles", []),
                                               self.c["clearance"]):
                    out.append((i, d))
        self._endpoint_cache[pt] = out
        return out

    def _smooth(self, wps):
        if len(wps) <= 2:
            return list(wps)
        obs = self.c.get("obstacles", [])
        cl = self.c["clearance"]
        out = [wps[0]]
        i = 0
        while i < len(wps) - 1:
            nxt = i + 1
            for j in range(len(wps) - 1, i, -1):
                if segment_clearance_at_least(wps[i], wps[j], obs, cl):
                    nxt = j
                    break
            out.append(wps[nxt])
            i = nxt
        guard = 0
        while len(out) > 30 and guard < 200:
            guard += 1
            removed = False
            for k in range(1, len(out) - 1):
                if segment_clearance_at_least(out[k - 1], out[k + 1], obs, cl):
                    del out[k]
                    removed = True
                    break
            if not removed:
                break
        return out

    def _astar(self, p_start, p_goal, mode="shortest", penalty_routes=(),
               penalty_strength=4.0):
        g = self._build_grid()
        coords, index, pt_clear = g["coords"], g["index"], g["pt_clear"]
        if not coords:
            return None
        c = self.c
        weights = [1.0] * len(coords)
        if mode == "clearance" and c.get("obstacles"):
            for i, dmin in enumerate(pt_clear):
                weights[i] = 1.0 + 2.5 * math.exp(-max(0.0, min(dmin, 10.0)
                                                       - c["clearance"]) / 0.75)
        if penalty_routes:
            for i, p in enumerate(coords):
                d = min(point_polyline_distance(p, r) for r in penalty_routes)
                weights[i] *= 1.0 + penalty_strength * math.exp(-((d / 1.2) ** 2))
        start_conn = self._endpoint_connections(p_start)
        goal_conn = dict(self._endpoint_connections(p_goal))
        goal_t = tuple(float(x) for x in p_goal)

        def coord_of(key):
            if key == -1:
                return tuple(float(x) for x in p_start)
            if key == -2:
                return goal_t
            return coords[key]

        def neighbors(key):
            if key == -1:
                for idx, seglen in start_conn:
                    yield idx, seglen * weights[idx]
                if segment_clearance_at_least(coord_of(-1), goal_t,
                                               c.get("obstacles", []),
                                               c["clearance"]):
                    yield -2, dist(coord_of(-1), goal_t)
                return
            if key == -2:
                return
            if key in goal_conn:
                yield -2, goal_conn[key]
            p = coords[key]
            pos = self._axis_pos(p)
            for dx, dy, dz in _OFFSETS26:
                nidx = index.get((pos[0] + dx, pos[1] + dy, pos[2] + dz))
                if nidx is None:
                    continue
                np_ = coords[nidx]
                if c.get("obstacles"):
                    mid = tuple((p[k] + np_[k]) / 2.0 for k in range(3))
                    if min(point_box_distance(mid, o["min"], o["max"])
                           for o in c["obstacles"]) < c["clearance"] - 1e-6:
                        continue
                yield nidx, dist(p, np_) * weights[nidx]

        dist_map = {-1: 0.0}
        parent = {}
        counter = 0
        heap = [(dist(coord_of(-1), goal_t), 0.0, counter, -1)]
        while heap:
            _, gu, _, u = heapq.heappop(heap)
            if gu > dist_map.get(u, math.inf) + 1e-12:
                continue
            if u == -2:
                break
            for v, w in neighbors(u):
                nd = gu + w
                if nd < dist_map.get(v, math.inf) - 1e-12:
                    dist_map[v] = nd
                    parent[v] = u
                    counter += 1
                    heapq.heappush(heap, (nd + dist(coord_of(v), goal_t),
                                           nd, counter, v))
        if -2 not in parent:
            return None
        keys = [-2]
        while keys[-1] != -1:
            keys.append(parent[keys[-1]])
        path = [coord_of(k) for k in reversed(keys)]
        return self._smooth(simplify_collinear(path))

    def _axis_pos(self, p):
        g = self._build_grid()
        if not hasattr(self, "_axis_maps"):
            self._axis_maps = [{v: i for i, v in enumerate(axis)}
                               for axis in g["axes"]]
        return tuple(self._axis_maps[d][p[d]] for d in range(3))

    def _one_grid(self, mode):
        path = self._astar(tuple(self.c["start"]), tuple(self.c["goal"]), mode)
        return [path] if path else []

    def _grid_clearance_candidates(self):
        out = self._one_grid("clearance")
        out += self._visibility_candidates(6)
        scored = []
        for path in out:
            m = validate_waypoints(path, self.c)
            scored.append((-(m["min_clearance_m"]), m["length_m"], path))
        scored.sort(key=lambda t: (t[0], t[1]))
        return [p for _, _, p in scored[:3]]

    def _grid_penalty_candidates(self, count, strength=4.0):
        pure = self._astar(tuple(self.c["start"]), tuple(self.c["goal"]))
        routes = [pure] if pure else []
        out = list(routes)
        for _ in range(count):
            if not routes:
                break
            r = self._astar(tuple(self.c["start"]), tuple(self.c["goal"]),
                            "penalty", penalty_routes=routes,
                            penalty_strength=strength)
            if r:
                routes.append(r)
                out.append(r)
        return out

    def _snap(self, via):
        g = self._build_grid()
        if not g["coords"]:
            return None
        return min(g["coords"], key=lambda p: dist(p, via))

    def _key_vias(self):
        c = self.c
        start = tuple(c["start"])
        vias = []  # (label, coord)
        cl = c["clearance"]
        for oi, obs in enumerate(c.get("obstacles", [])):
            lo, hi = obs["min"], obs["max"]
            cx, cy = (lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0
            vias.append((f"north{oi}", (cx, hi[1] + cl + 0.75, start[2])))
            vias.append((f"south{oi}", (cx, lo[1] - cl - 0.75, start[2])))
            vias.append((f"over{oi}", (cx, cy, hi[2] + cl + 0.75)))
            vias.append((f"under{oi}", (cx, cy, lo[2] - cl - 0.75)))
        obs_list = c.get("obstacles", [])
        for i in range(len(obs_list)):
            for j in range(len(obs_list)):
                if i == j:
                    continue
                a, b = obs_list[i], obs_list[j]
                if b["min"][1] >= a["max"][1]:
                    lo_free = a["max"][1] + cl
                    hi_free = b["min"][1] - cl
                    if lo_free <= hi_free + 1e-9:
                        cx = (max(a["min"][0], b["min"][0]) +
                              min(a["max"][0], b["max"][0])) / 2.0
                        y = (lo_free + hi_free) / 2.0
                        vias.append(("gap", (cx, y, start[2])))
                        vias.append(("gap", (cx, y, c["max_altitude"] - 0.25)))
                if b["min"][2] >= a["max"][2]:
                    lo_free = a["max"][2] + cl
                    hi_free = b["min"][2] - cl
                    if lo_free <= hi_free + 1e-9:
                        cx = (max(a["min"][0], b["min"][0]) +
                              min(a["max"][0], b["max"][0])) / 2.0
                        cy = (max(a["min"][1], b["min"][1]) +
                              min(a["max"][1], b["max"][1])) / 2.0
                        vias.append(("gap", (cx, cy, (lo_free + hi_free) / 2.0)))
        lo_b, hi_b = c["bounds_min"], c["bounds_max"]
        mx = (start[0] + c["goal"][0]) / 2.0
        my = (start[1] + c["goal"][1]) / 2.0
        vias.append(("northb", (mx, hi_b[1] - 0.5, start[2])))
        vias.append(("southb", (mx, lo_b[1] + 0.5, start[2])))
        vias.append(("overt", (mx, my, c["max_altitude"] - 0.25)))
        vias.append(("underb", (mx, my, lo_b[2] + 0.5)))
        out, seen = [], set()
        for label, p in vias:
            pc = self._clip(p)
            key = (label, tuple(round(x, 3) for x in pc))
            if key not in seen:
                seen.add(key)
                out.append((label, pc))
        return out

    def _grid_via_path(self, via):
        snapped = self._snap(via)
        if snapped is None:
            return None
        start, goal = tuple(self.c["start"]), tuple(self.c["goal"])
        left = self._astar(start, snapped)
        if not left:
            return None
        right = self._astar(snapped, goal)
        if not right:
            return None
        return simplify_collinear(left + right[1:])

    def _grid_via_candidates(self, kind, limit=3):
        vias = self._key_vias()
        if kind:
            prefix = {"north": "north", "south": "south", "over": "over",
                      "under": "under", "gap": "gap"}[kind]
            vias = [v for v in vias if v[0].startswith(prefix)]
        out = []
        for _, via in vias[:limit]:
            path = self._grid_via_path(via)
            if path:
                out.append(path)
        return out

    def _z_variant_candidates(self):
        out = []
        bases = self._visibility_candidates(3) or self._one_grid("shortest")
        alt_z = self.c["max_altitude"] - 0.25
        lo_z = self.c["bounds_min"][2] + 0.5
        for base in bases:
            for z in (alt_z, lo_z):
                variant = [base[0]] + [(p[0], p[1], z) for p in base[1:-1]] + [base[-1]]
                out.append(simplify_collinear(variant))
        out += self._grid_via_candidates("north", limit=1)
        return out
