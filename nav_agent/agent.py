"""Agent loop: LLM chooses tools, deterministic code executes them.

One turn = one LLM decision (update_constraints / generate_routes /
check_infeasibility / finish). Tool execution is retried at most 3 times,
planning attempts are capped at 12, and only candidates returned by the
deterministic generator and passed by deterministic validation can enter
the result. A controller escalation path guarantees the same guarantees
even if a live LLM finishes prematurely or fails after bounded retries.
"""
import copy
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from .feasibility import check_feasibility
from .generator import RouteGenerator
from .interpret import parse_request
from .llm import ESCALATION, _normalize_action, create_llm_client_safe, stub_policy
from .validation import (CHECK_ORDER, rank_candidates, select_distinct,
                         validate_waypoints)

MAX_ATTEMPTS = 12
DELTA_KEYS = {"preference", "max_altitude", "max_distance", "clearance",
              "use_case", "case", "obstacle_ids", "remove_obstacle_ids",
              "no_obstacles", "start", "goal"}


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(float(v))


def _is_point(v):
    return isinstance(v, list) and len(v) == 3 and all(_is_number(x) for x in v)


class JsonLineLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.events = []

    def log(self, event):
        record = {"ts": datetime.now(timezone.utc).isoformat(), **event}
        self.events.append(record)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
        except Exception:
            pass


def load_scene_file(path):
    """Returns (data, error). error is None on success."""
    p = Path(path)
    try:
        raw = p.read_text(encoding="utf-8")
        data = json.loads(raw)
    except FileNotFoundError:
        return None, f"scene file not found: {path}"
    except Exception as exc:
        return None, f"scene file is not valid JSON: {exc}"
    err = _validate_scene(data)
    if err:
        return None, err
    return data, None


def _validate_scene(data):
    if not isinstance(data, dict):
        return "scene JSON must be an object"
    for field in ("id", "bounds", "start", "goal", "max_altitude",
                  "max_distance", "clearance", "obstacles"):
        if field not in data:
            return f"scene missing required field {field!r}"
    if not isinstance(data["id"], str) or not data["id"]:
        return "scene id must be a non-empty string"
    bounds = data["bounds"]
    if not isinstance(bounds, dict) or not _is_point(bounds.get("min")) \
            or not _is_point(bounds.get("max")):
        return "scene bounds must have min/max points"
    if any(bounds["min"][i] > bounds["max"][i] for i in range(3)):
        return "scene bounds min must not exceed max"
    for label in ("start", "goal"):
        if not _is_point(data[label]):
            return f"scene {label} must be a 3-number point"
    if not _is_number(data["max_altitude"]) or data["max_altitude"] < 0:
        return "scene max_altitude must be a non-negative number"
    if not _is_number(data["max_distance"]) or data["max_distance"] <= 0:
        return "scene max_distance must be a positive number"
    if not _is_number(data["clearance"]) or data["clearance"] < 0:
        return "scene clearance must be a non-negative number"
    if not isinstance(data["obstacles"], list):
        return "scene obstacles must be a list"
    for obs in data["obstacles"]:
        if not isinstance(obs, dict) or not isinstance(obs.get("id"), str) \
                or not _is_point(obs.get("min")) or not _is_point(obs.get("max")):
            return "each obstacle needs id and min/max points"
        if any(obs["min"][i] > obs["max"][i] for i in range(3)):
            return f"obstacle {obs['id']} min must not exceed max"
    pref = data.get("preference", "shortest")
    if pref not in ("shortest", "clearance"):
        return "scene preference must be 'shortest' or 'clearance'"
    return None


def constraints_from_scene(data):
    return {
        "scene_id": data["id"],
        "bounds_min": list(data["bounds"]["min"]),
        "bounds_max": list(data["bounds"]["max"]),
        "start": list(data["start"]),
        "goal": list(data["goal"]),
        "max_altitude": data["max_altitude"],
        "max_distance": data["max_distance"],
        "clearance": data["clearance"],
        "obstacles": copy.deepcopy(data["obstacles"]),
        "preference": data.get("preference", "shortest"),
    }


def resolve_case_file(scene_path, token):
    folder = Path(scene_path).parent
    t = str(token).strip()
    candidates = []
    if t.lower().startswith("case"):
        candidates.append(f"{t.lower()}.json")
    candidates += [f"case_{t.lower()}.json", f"case_{t.upper()}.json",
                   f"{t.lower()}.json", f"{t}.json"]
    for name in candidates:
        p = folder / name
        if p.is_file():
            return p
    return None


class NavigationAgent:
    def __init__(self, scene_path, request, session_path=None,
                 llm_client=None, logger=None):
        self.scene_path = Path(scene_path)
        self.request = request if isinstance(request, str) else (
            "" if request is None else str(request))
        self.session_path = Path(session_path) if session_path else None
        if logger is None:
            root = Path(__file__).resolve().parent.parent
            logger = JsonLineLogger(root / "logs" / "agent.jsonl")
        self.logger = logger
        self._config_error = None
        if llm_client is None:
            llm_client, err = create_llm_client_safe()
            self._config_error = err
        self.llm = llm_client
        self.attempts = 0
        self.pool = []
        self.rejected = []
        self.history = []
        self.strategies_tried = []
        self.failed_strategies = []
        self.feasibility = None
        self.interpreted = False
        self.constraints = None
        self.scene_id = "unknown"
        self.obstacle_pool = []
        self._generator = None
        self._generator_sig = None
        self._seen_candidates = set()
        self._distinct_cache = {}
        self._last_tool_error = None
        self._generate_succeeded = False

    # ---------------------------------------------------------------- log
    def _log(self, event, **kw):
        self.logger.log({"event": event, **kw})

    # ---------------------------------------------------------------- run
    def run(self):
        if self._config_error:
            self._log("llm_config_fallback", detail=self._config_error,
                      decision="using stub LLM after configuration error")
        data, scene_error = load_scene_file(self.scene_path)
        self.scene_id = self._peek_scene_id(data)
        if scene_error:
            self._log("malformed_input", detail=scene_error)
            return self._error_result("MALFORMED_INPUT", scene_error)
        if not isinstance(self.request, str) or not self.request.strip():
            msg = "request is empty or missing"
            self._log("malformed_input", detail=msg)
            return self._error_result("MALFORMED_INPUT", msg)

        self._init_state(data)
        for _ in range(40):
            observation = self._observation()
            # Constraint interpretation is deterministic: never depend on the
            # LLM to correctly apply the user's constraint changes. Once
            # interpreted, the LLM chooses the planning strategy.
            if not observation.get("interpreted"):
                action = _normalize_action(stub_policy(observation))
                source = "controller_interpretation"
            else:
                action = self._decide_with_retries(observation)
                source = "llm"
            tool, args = action["tool"], action.get("args", {})
            call_id = action.get("_tool_call_id")
            self._log("llm_decision", tool=tool, args=_compact(args),
                      attempts=self.attempts, source=source)
            result, error = self._call_tool(tool, args)
            self.history.append({"tool": tool, "args": args, "result": result,
                                 "tool_call_id": call_id})
            if error:
                self._last_tool_error = error
                if tool == "generate_routes":
                    strat = str(args.get("strategy", "all"))
                    if strat not in self.failed_strategies:
                        self.failed_strategies.append(strat)
            if tool == "finish":
                break
        self._post_loop_escalation()
        result = self._final_result()
        if result["status"] != "error" and self.session_path:
            self._save_session()
        self._log("decision", status=result["status"],
                  attempts=result["attempts"],
                  recommended=result["recommended_route_id"],
                  detail=result["explanation"][:200])
        return result

    def _peek_scene_id(self, data):
        if data and isinstance(data.get("id"), str) and data["id"]:
            return data["id"]
        try:
            parsed = json.loads(self.scene_path.read_text(encoding="utf-8"))
            if isinstance(parsed.get("id"), str) and parsed["id"]:
                return parsed["id"]
        except Exception:
            pass
        return self.scene_path.stem or "unknown"

    def _init_state(self, data):
        session_state = self._load_session()
        if session_state:
            self.constraints = session_state
            self._log("session_loaded", scene_id=self.constraints["scene_id"])
        else:
            self.constraints = constraints_from_scene(data)
        self.scene_id = self.constraints["scene_id"]
        pool = {}
        for obs in data["obstacles"]:
            pool[obs["id"]] = copy.deepcopy(obs)
        for obs in self.constraints.get("obstacles", []):
            pool.setdefault(obs["id"], copy.deepcopy(obs))
        self.obstacle_pool = list(pool.values())

    def _load_session(self):
        if not self.session_path or not self.session_path.is_file():
            return None
        try:
            state = json.loads(self.session_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self._log("session_load_failed", detail=str(exc),
                      decision="reinitialising from scene")
            return None
        keys = {"scene_id", "bounds_min", "bounds_max", "start", "goal",
                "max_altitude", "max_distance", "clearance", "obstacles",
                "preference"}
        if not isinstance(state, dict) or not keys.issubset(state):
            self._log("session_load_failed", detail="missing fields",
                      decision="reinitialising from scene")
            return None
        if not _is_point(state["bounds_min"]) or not _is_point(state["bounds_max"]) \
                or not _is_point(state["start"]) or not _is_point(state["goal"]) \
                or not _is_number(state["max_altitude"]) \
                or not _is_number(state["max_distance"]) \
                or not _is_number(state["clearance"]) \
                or not isinstance(state["obstacles"], list) \
                or state["preference"] not in ("shortest", "clearance"):
            self._log("session_load_failed", detail="invalid fields",
                      decision="reinitialising from scene")
            return None
        state = copy.deepcopy(state)
        state.pop("version", None)
        return state

    def _save_session(self):
        state = {"version": 1, **copy.deepcopy(self.constraints)}
        try:
            self.session_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.session_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
            tmp.replace(self.session_path)
            self._log("session_saved", path=str(self.session_path))
        except Exception as exc:
            self._log("session_save_failed", detail=str(exc))

    # ------------------------------------------------------------- LLM loop
    def _observation(self):
        c = self.constraints or {}
        return {
            "request": self.request,
            "constraints": {
                "scene_id": c.get("scene_id"), "start": c.get("start"),
                "goal": c.get("goal"), "bounds_min": c.get("bounds_min"),
                "bounds_max": c.get("bounds_max"),
                "max_altitude": c.get("max_altitude"),
                "max_distance": c.get("max_distance"),
                "clearance": c.get("clearance"),
                "obstacle_ids": [o.get("id") for o in c.get("obstacles", [])],
                "preference": c.get("preference"),
            },
            "obstacle_ids": [o.get("id") for o in c.get("obstacles", [])],
            "interpreted": self.interpreted,
            "attempts": self.attempts,
            "max_attempts": MAX_ATTEMPTS,
            "valid_total": len(self.pool),
            "distinct_valid": self._distinct_count(),
            "feasibility": self.feasibility,
            "strategies_tried": list(self.strategies_tried),
            "failed_strategies": list(self.failed_strategies),
            "history": copy.deepcopy(self.history),
        }

    def _decide_with_retries(self, observation):
        last = None
        for retry in range(1, 4):
            try:
                raw = self.llm.decide(copy.deepcopy(observation))
                action = _normalize_action(raw)
                return action
            except Exception as exc:
                last = exc
                self._log("llm_failure", retry=retry, detail=str(exc),
                          decision="bounded retry (max 3)")
        self._log("llm_fallback", detail=str(last),
                  decision="using stub tool-selection policy after 3 failures")
        return _normalize_action(stub_policy(observation))

    def _call_tool(self, tool, args):
        last = None
        for retry in range(1, 4):
            try:
                result = self._execute_once(tool, args)
                self._log("tool_call", tool=tool, retry=retry, outcome="ok",
                          attempts=self.attempts, result=_compact(result))
                return result, None
            except Exception as exc:
                last = exc
                self._log("tool_failure", tool=tool, retry=retry,
                          outcome="error", detail=str(exc),
                          decision="bounded retry (max 3)")
        return {"error": f"{tool} failed after 3 retries: {last}"}, str(last)

    def _execute_once(self, tool, args):
        if tool == "update_constraints":
            delta = args.get("delta") if isinstance(args.get("delta"), dict) else args
            delta = {k: v for k, v in (delta or {}).items() if k in DELTA_KEYS}
            return self._apply_delta(delta)
        if tool == "generate_routes":
            return self._tool_generate(args)
        if tool == "check_infeasibility":
            self.feasibility = check_feasibility(self.constraints)
            return dict(self.feasibility)
        if tool == "finish":
            return {"finished": True, "summary": str(args.get("summary", ""))}
        raise ValueError(f"unknown tool {tool}")

    def _tool_generate(self, args):
        if self.attempts >= MAX_ATTEMPTS:
            return {"error": "attempt limit reached", "attempts": self.attempts}
        strategy = str(args.get("strategy") or "all")
        try:
            seed = int(args.get("seed_variant") or 0)
        except Exception:
            seed = 0
        gen = self._get_generator()
        outcome = gen.generate(strategy=strategy, seed_variant=seed)
        for failure in outcome.get("failures", []):
            self._log("generator_subfailure", strategy=strategy,
                      detail=str(failure.get("error", "")),
                      source=str(failure.get("source", "")))
        self.attempts += 1
        self._generate_succeeded = True
        if strategy not in self.strategies_tried:
            self.strategies_tried.append(strategy)
        new_valid = 0
        new_rejected = []
        for cand in outcome.get("candidates", []):
            wps = self._finalize(cand)
            key = tuple(tuple(p) for p in wps)
            if key in self._seen_candidates:
                continue
            self._seen_candidates.add(key)
            metrics = validate_waypoints(wps, self.constraints)
            record = {"waypoints": wps, "length_m": metrics["length_m"],
                      "min_clearance_m": metrics["min_clearance_m"]}
            if metrics["valid"]:
                self.pool.append(record)
                new_valid += 1
            else:
                failed = [f for f in CHECK_ORDER
                          if f in metrics["failed_checks"]]
                self.rejected.append({"waypoints": wps, "failed_checks": failed})
                new_rejected.append({"failed_checks": failed,
                                     "length_m": round(metrics["length_m"], 3)})
        return {"attempt": self.attempts, "strategy": strategy,
                "candidates_returned": len(outcome.get("candidates", [])),
                "new_valid": new_valid, "new_rejected": len(new_rejected),
                "valid_total": len(self.pool),
                "distinct_valid": self._distinct_count(),
                "attempts_remaining": MAX_ATTEMPTS - self.attempts}

    def _get_generator(self):
        sig = json.dumps(self.constraints, sort_keys=True)
        if sig != self._generator_sig:
            self._generator = RouteGenerator(copy.deepcopy(self.constraints))
            self._generator_sig = sig
        return self._generator

    def _finalize(self, cand):
        start = list(self.constraints["start"])
        goal = list(self.constraints["goal"])
        if len(cand) <= 2:
            return [start, goal]
        middle = [[round(float(x), 3) for x in p] for p in cand[1:-1]]
        return [start] + middle + [goal]

    def _distinct_count(self):
        if not self.pool:
            return 0
        key = tuple(sorted(tuple(tuple(p) for p in c["waypoints"])
                             for c in self.pool))
        if key not in self._distinct_cache:
            self._distinct_cache[key] = len(self._selected())
        return self._distinct_cache[key]

    def _selected(self):
        # Prefer routes with a small safety margin above the required
        # clearance; exact-grazing routes (valid within tolerance) are
        # only used to fill the set when needed (e.g. a zero-width gap).
        ranked_all = rank_candidates(self.pool, self.constraints["preference"])
        margin = 0.05 if self.constraints["clearance"] > 0 else 0.0
        floor = self.constraints["clearance"] + margin
        preferred = [c for c in ranked_all
                     if c["min_clearance_m"] >= floor - 1e-9]
        selected = select_distinct(preferred)
        if len(selected) < 3:
            selected = select_distinct(ranked_all, initial=selected)
        return selected

    # ------------------------------------------------------- delta handling
    def _apply_delta(self, delta):
        applied, skipped = [], []
        c = self.constraints
        before = copy.deepcopy(c)

        token = delta.get("use_case") or delta.get("case")
        if token:
            path = resolve_case_file(self.scene_path, token)
            if path is None:
                skipped.append(f"use_case {token!r}: no such case file")
            else:
                case_data, err = load_scene_file(path)
                if err:
                    skipped.append(f"use_case {token!r}: {err}")
                else:
                    c["obstacles"] = copy.deepcopy(case_data["obstacles"])
                    c["scene_id"] = case_data["id"]
                    self.scene_id = case_data["id"]
                    for obs in case_data["obstacles"]:
                        if obs["id"] not in {o["id"] for o in self.obstacle_pool}:
                            self.obstacle_pool.append(copy.deepcopy(obs))
                    applied.append("use_case")

        if delta.get("no_obstacles"):
            c["obstacles"] = []
            applied.append("no_obstacles")
        elif isinstance(delta.get("obstacle_ids"), list):
            pool_by_id = {o["id"]: o for o in self.obstacle_pool}
            for o in c["obstacles"]:
                pool_by_id.setdefault(o["id"], o)
            selected, unknown = [], []
            for oid in delta["obstacle_ids"]:
                if oid in pool_by_id:
                    selected.append(copy.deepcopy(pool_by_id[oid]))
                else:
                    unknown.append(str(oid))
            if unknown and not selected:
                skipped.append(f"obstacle_ids unknown: {unknown}")
            else:
                c["obstacles"] = selected
                applied.append("obstacle_ids")
                if unknown:
                    skipped.append(f"obstacle_ids unknown: {unknown}")
        if isinstance(delta.get("remove_obstacle_ids"), list):
            remove = set(delta["remove_obstacle_ids"])
            c["obstacles"] = [o for o in c["obstacles"] if o["id"] not in remove]
            applied.append("remove_obstacle_ids")

        numeric_rules = {
            "max_altitude": lambda v: v >= 0,
            "max_distance": lambda v: v > 0,
            "clearance": lambda v: v >= 0,
        }
        for field, ok in numeric_rules.items():
            if field in delta:
                if _is_number(delta[field]) and ok(float(delta[field])):
                    c[field] = delta[field]
                    applied.append(field)
                else:
                    skipped.append(f"{field} invalid: {delta[field]!r}")
        if delta.get("preference") in ("shortest", "clearance"):
            c["preference"] = delta["preference"]
            applied.append("preference")
        elif "preference" in delta:
            skipped.append(f"preference invalid: {delta['preference']!r}")
        for field in ("start", "goal"):
            if field in delta:
                if _is_point(delta[field]):
                    c[field] = list(delta[field])
                    applied.append(field)
                else:
                    skipped.append(f"{field} invalid: {delta[field]!r}")

        self.interpreted = True
        if _relevant(c) != _relevant(before):
            self.pool, self.rejected = [], []
            self._seen_candidates = set()
            self._distinct_cache = {}
            self.feasibility = None
            self._log("constraints_changed", applied=applied, skipped=skipped,
                      decision="pool cleared; replanning under new constraints")
        return {"applied": applied, "skipped": skipped,
                "constraints": self._observation()["constraints"]}

    # ------------------------------------------------------------- escalation
    def _post_loop_escalation(self):
        if not self.interpreted:
            delta = parse_request(self.request,
                                  [o["id"] for o in self.constraints["obstacles"]])
            result, _ = self._call_tool("update_constraints", {"delta": delta})
            self.history.append({"tool": "update_constraints",
                                 "args": {"delta": delta}, "result": result,
                                 "tool_call_id": None})
            self._log("controller_escalation", detail="interpretation missing",
                      decision="applied deterministic request interpretation")
        if self._distinct_count() >= 3:
            return
        if not self.pool and self.feasibility is None:
            result, _ = self._call_tool("check_infeasibility", {})
            self.history.append({"tool": "check_infeasibility", "args": {},
                                 "result": result, "tool_call_id": None})
        guard = 0
        while (self._distinct_count() < 3 and self.attempts < MAX_ATTEMPTS
               and not (self.feasibility and self.feasibility.get("proven"))
               and guard < 20):
            guard += 1
            nxt = None
            for strat in ESCALATION:
                if strat not in self.strategies_tried \
                        and strat not in self.failed_strategies:
                    nxt = strat
                    break
            if nxt is None:
                break
            self._log("controller_escalation", strategy=nxt, attempts=self.attempts,
                      decision="trying another strategy before finalising")
            result, error = self._call_tool("generate_routes", {"strategy": nxt})
            self.history.append({"tool": "generate_routes",
                                 "args": {"strategy": nxt}, "result": result,
                                 "tool_call_id": None})
            if error and nxt not in self.failed_strategies:
                self.failed_strategies.append(nxt)

    # ------------------------------------------------------------- results
    def _final_result(self):
        selected = self._selected()
        n = len(selected)
        if n == 0 and not self._generate_succeeded and \
                not (self.feasibility and self.feasibility.get("proven")):
            detail = self._last_tool_error or "route generator never succeeded"
            return self._error_result("TOOL_FAILURE", detail)
        if n == 3:
            status, shortfall = "ok", None
        elif n >= 1:
            status = "partial"
            shortfall = {"kind": "budget_exhausted",
                         "code": "SEARCH_BUDGET_EXHAUSTED",
                         "reason": (f"Only {n} distinct valid route(s) found "
                                    f"after {self.attempts} planning attempts "
                                    f"(max {MAX_ATTEMPTS}); no proof that more "
                                    f"distinct routes cannot exist")}
        elif self.feasibility and self.feasibility.get("proven"):
            status = "infeasible"
            shortfall = {"kind": "proven",
                         "code": self.feasibility["code"],
                         "reason": self.feasibility["reason"]}
        else:
            status = "not_found"
            shortfall = {"kind": "budget_exhausted",
                         "code": "SEARCH_BUDGET_EXHAUSTED",
                         "reason": (f"No valid route found after "
                                    f"{self.attempts} planning attempts "
                                    f"(max {MAX_ATTEMPTS}) and infeasibility "
                                    f"could not be proven")}
        return self._build_result(status, selected, shortfall=shortfall)

    def _build_result(self, status, selected, shortfall=None, error=None):
        c = self.constraints
        routes = []
        for i, cand in enumerate(selected, start=1):
            routes.append({
                "id": f"R{i}", "rank": i,
                "waypoints": cand["waypoints"],
                "length_m": round(float(cand["length_m"]), 3),
                "min_clearance_m": round(float(cand["min_clearance_m"]), 3),
                "validation": {"status": "valid", "checks": {
                    "obstacle_clearance": True, "bounds": True,
                    "altitude": True, "distance": True}},
            })
        result = {
            "schema_version": "1.0",
            "scene_id": c["scene_id"] if c else self.scene_id,
            "request": self.request,
            "status": status,
            "preference": None if status == "error" else c["preference"],
            "constraints_applied": None if status == "error" else {
                "start": c["start"], "goal": c["goal"],
                "max_altitude": c["max_altitude"],
                "max_distance": c["max_distance"],
                "clearance": c["clearance"],
                "obstacle_ids": [o["id"] for o in c["obstacles"]],
            },
            "routes": routes,
            "recommended_route_id": routes[0]["id"] if routes else None,
            "attempts": self.attempts,
            "max_attempts": MAX_ATTEMPTS,
            "explanation": "",
        }
        if self.rejected:
            result["rejected_routes"] = [
                {"id": f"X{i}", "waypoints": r["waypoints"],
                 "failed_checks": r["failed_checks"]}
                for i, r in enumerate(self.rejected[:10], start=1)
            ]
        result["explanation"] = self._explain(status, routes, error)
        if shortfall:
            result["shortfall"] = shortfall
        if error:
            result["error"] = error
        return result

    def _error_result(self, code, message):
        base = {
            "schema_version": "1.0",
            "scene_id": self.scene_id,
            "request": self.request,
            "status": "error",
            "preference": None,
            "constraints_applied": None,
            "routes": [],
            "recommended_route_id": None,
            "attempts": self.attempts,
            "max_attempts": MAX_ATTEMPTS,
            "explanation": f"Error ({code}): {message}",
            "error": {"code": code, "message": str(message)},
        }
        if self.rejected:
            base["rejected_routes"] = [
                {"id": f"X{i}", "waypoints": r["waypoints"],
                 "failed_checks": r["failed_checks"]}
                for i, r in enumerate(self.rejected[:10], start=1)
            ]
        return base

    def _explain(self, status, routes, error):
        c = self.constraints
        if status == "ok":
            parts = []
            for r in routes:
                parts.append(f"{r['id']}: {r['length_m']:.3f} m, "
                             f"min clearance {r['min_clearance_m']:.3f} m")
            if c["preference"] == "clearance":
                lead = (f"{routes[0]['id']} is recommended: greatest minimum "
                        f"clearance {routes[0]['min_clearance_m']:.3f} m of "
                        f"3 distinct valid routes (length "
                        f"{routes[0]['length_m']:.3f} m)")
            else:
                lead = (f"{routes[0]['id']} is recommended: shortest of "
                        f"3 distinct valid routes at "
                        f"{routes[0]['length_m']:.3f} m with minimum "
                        f"clearance {routes[0]['min_clearance_m']:.3f} m")
            return (lead + "; " + "; ".join(parts) + ". All routes satisfy "
                    f"bounds, altitude <= {c['max_altitude']} m, clearance "
                    f">= {c['clearance']} m and distance <= "
                    f"{c['max_distance']} m" +
                    (f"; {len(self.rejected)} rejected candidate(s) failed "
                     "validation and were excluded" if self.rejected else "") +
                    ".")
        if status == "partial":
            r = routes[0]
            return (f"Only {len(routes)} distinct valid route(s) found after "
                    f"{self.attempts} attempts; best is {r['id']} at "
                    f"{r['length_m']:.3f} m with minimum clearance "
                    f"{r['min_clearance_m']:.3f} m. No proof that more "
                    f"distinct routes cannot exist (budget exhausted).")
        if status == "infeasible":
            sf = self.feasibility or {}
            return (f"No valid route exists (proven infeasibility) after "
                    f"{self.attempts} attempt(s) under altitude <= "
                    f"{c['max_altitude']} m, clearance >= {c['clearance']} m, "
                    f"distance <= {c['max_distance']} m: "
                    f"{sf.get('reason', 'proven infeasible')}.")
        if status == "not_found":
            return (f"No valid route found after {self.attempts} attempts "
                    f"(max {MAX_ATTEMPTS}) under altitude <= "
                    f"{c['max_altitude']} m, clearance >= {c['clearance']} m, "
                    f"distance <= {c['max_distance']} m, and infeasibility "
                    f"could not be proven.")
        return f"Error: {error}"


def _compact(obj):
    try:
        text = json.dumps(obj, default=str)
    except Exception:
        text = str(obj)
    return text[:600]


def _relevant(c):
    return json.dumps({k: c.get(k) for k in
                       ("start", "goal", "max_altitude", "max_distance",
                        "clearance", "obstacles", "preference", "scene_id")},
                      sort_keys=True)
