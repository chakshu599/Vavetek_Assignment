"""LLM providers: OpenAI-compatible, Ollama, and an offline stub.

Provider selection is a single setting: LLM_PROVIDER (env or .env).
  LLM_PROVIDER=openai   OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL
  LLM_PROVIDER=ollama   OLLAMA_BASE_URL, OLLAMA_MODEL
  LLM_PROVIDER=stub     deterministic offline stub (default; used by tests)
The agent loop is provider-agnostic: every provider returns one action
{"tool":..., "args":{...}} per turn (native tool calls when supported,
otherwise a JSON action in the message content).
"""
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from .interpret import parse_request

ESCALATION = ["all", "grid_via", "clearance", "north", "south", "over",
              "gap", "visibility", "penalty", "z_variants", "grid",
              "perturbation"]
TOOL_ALIASES = {
    "interpret_request": "update_constraints",
    "apply_constraints": "update_constraints",
    "set_constraints": "update_constraints",
    "generate_route": "generate_routes",
    "generate_candidates": "generate_routes",
    "check_feasibility": "check_infeasibility",
    "done": "finish",
}
KNOWN_TOOLS = {"update_constraints", "generate_routes",
               "check_infeasibility", "finish"}

TOOL_DEFS = [
    {"type": "function", "function": {
        "name": "update_constraints",
        "description": "Set the structured constraints implied by the user "
                       "request. Only include fields the user mentioned or "
                       "changed; omitted fields keep their previous values.",
        "parameters": {"type": "object", "properties": {
            "preference": {"type": "string", "enum": ["shortest", "clearance"]},
            "max_altitude": {"type": "number"},
            "max_distance": {"type": "number"},
            "clearance": {"type": "number"},
            "use_case": {"type": "string",
                         "description": "e.g. 'B' means adopt case_b.json "
                                        "obstacles from the scene folder"},
            "obstacle_ids": {"type": "array", "items": {"type": "string"}},
            "remove_obstacle_ids": {"type": "array", "items": {"type": "string"}},
            "no_obstacles": {"type": "boolean"},
            "start": {"type": "array", "items": {"type": "number"}},
            "goal": {"type": "array", "items": {"type": "number"}},
        }}}},
    {"type": "function", "function": {
        "name": "generate_routes",
        "description": "Call the deterministic route generator with a "
                       "strategy and validate every candidate it returns. "
                       "Never invent waypoints or metrics yourself.",
        "parameters": {"type": "object", "properties": {
            "strategy": {"type": "string",
                         "enum": ["all", "grid_via", "clearance", "north",
                                  "south", "over", "gap", "visibility",
                                  "penalty", "z_variants", "grid",
                                  "perturbation", "direct"]},
            "seed_variant": {"type": "integer"},
        }}}},
    {"type": "function", "function": {
        "name": "check_infeasibility",
        "description": "Ask the deterministic checker whether infeasibility "
                       "is proven (invalid start/goal, distance limit, or a "
                       "wall spanning the cross-section).",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "finish",
        "description": "End planning: either 3 distinct valid routes exist, "
                       "infeasibility is proven, or attempts are exhausted.",
        "parameters": {"type": "object", "properties": {
            "summary": {"type": "string"}}}}},
]

SYSTEM_PROMPT = (
    "You are an autonomous 3D navigation agent. You must use tools; route "
    "generation, lengths and validation are done by deterministic tools - "
    "never invent waypoints or metrics. First call update_constraints with "
    "ONLY the changes the user request mentions (preference, altitude, "
    "distance, clearance, use_case like 'B', obstacle_ids/remove/no_obstacles, "
    "start/goal). Then call generate_routes (usually strategy 'all'). "
    "If no valid route was found, call check_infeasibility. Try other "
    "strategies (grid_via, clearance, north, south, over, gap, penalty, "
    "z_variants) while attempts remain. Call finish when 3 distinct valid "
    "routes exist, infeasibility is proven, or attempts are exhausted. "
    "Reply with exactly one tool call per turn."
)


def stub_policy(observation):
    """Deterministic tool-selection policy used by the stub LLM and as the
    agent's fallback when a live LLM fails after bounded retries."""
    if not observation.get("interpreted"):
        delta = parse_request(observation.get("request", ""),
                              observation.get("obstacle_ids", []))
        return {"tool": "update_constraints", "args": {"delta": delta}}
    if observation.get("distinct_valid", 0) >= 3:
        return {"tool": "finish", "args": {"summary": "3 distinct valid routes"}}
    feas = observation.get("feasibility")
    if feas and feas.get("proven"):
        return {"tool": "finish", "args": {"summary": "infeasibility proven"}}
    attempts = observation.get("attempts", 0)
    if attempts == 0:
        return {"tool": "generate_routes", "args": {"strategy": "all"}}
    if observation.get("valid_total", 0) == 0 and feas is None:
        return {"tool": "check_infeasibility", "args": {}}
    tried = set(observation.get("strategies_tried", []))
    failed = set(observation.get("failed_strategies", []))
    for strat in ESCALATION:
        if strat not in tried and strat not in failed:
            return {"tool": "generate_routes", "args": {"strategy": strat}}
    return {"tool": "finish", "args": {"summary": "strategies exhausted"}}


class StubLLM:
    name = "stub"

    def decide(self, observation):
        return stub_policy(observation)


def _read_env_files():
    values = {}
    roots = [Path.cwd(), Path(__file__).resolve().parent.parent]
    for root in roots:
        p = root / ".env"
        if p.is_file():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    values[k.strip()] = v.strip().strip('"').strip("'")
            break
    return values


def load_config():
    file_values = _read_env_files()

    def get(key, default):
        return os.environ.get(key, file_values.get(key, default))

    return {
        "provider": get("LLM_PROVIDER", "stub").lower(),
        "openai_base_url": get("OPENROUTER_BASE_URL",
                               get("OPENAI_BASE_URL",
                                   "https://api.openai.com/v1")),
        "openai_api_key": get("OPENROUTER_API_KEY",
                              get("OPENAI_API_KEY", "")),
        "openai_model": get("OPENROUTER_MODEL",
                            get("OPENAI_MODEL", "gpt-4o-mini")),
        "ollama_base_url": get("OLLAMA_BASE_URL", "http://localhost:11434"),
        "ollama_model": get("OLLAMA_MODEL", "llama3.1"),
    }


def _extract_json_action(text):
    if not text:
        raise ValueError("empty LLM response")
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON action in LLM response: {text[:200]!r}")


def _normalize_action(obj):
    if not isinstance(obj, dict):
        raise ValueError("LLM action is not an object")
    tool = obj.get("tool") or obj.get("name") or ""
    tool = TOOL_ALIASES.get(tool, tool)
    args = obj.get("args") or obj.get("arguments") or obj.get("parameters") or {}
    if isinstance(args, str):
        args = json.loads(args)
    if tool not in KNOWN_TOOLS:
        raise ValueError(f"unknown tool {tool!r}")
    action = {"tool": tool, "args": args if isinstance(args, dict) else {}}
    if obj.get("_tool_call_id") or obj.get("tool_call_id"):
        action["_tool_call_id"] = obj.get("_tool_call_id") or obj.get("tool_call_id")
    return action


def _build_messages(observation, native_tool_role):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps({
            "request": observation.get("request", ""),
            "constraints": observation.get("constraints", {}),
            "attempts_used": observation.get("attempts", 0),
            "max_attempts": 12,
            "instruction": "Call update_constraints first with only the "
                           "changes mentioned in the request.",
        })},
    ]
    for entry in observation.get("history", []):
        action = {"tool": entry.get("tool"), "args": entry.get("args", {})}
        call_id = entry.get("tool_call_id")
        if native_tool_role and call_id:
            messages.append({"role": "assistant", "tool_calls": [{
                "id": call_id, "type": "function",
                "function": {"name": entry.get("tool"),
                             "arguments": json.dumps(entry.get("args", {}))}}]})
            messages.append({"role": "tool", "tool_call_id": call_id,
                             "content": json.dumps(entry.get("result", {}))})
        else:
            messages.append({"role": "assistant", "content": json.dumps(action)})
            messages.append({"role": "user", "content": "Tool result for " +
                             str(entry.get("tool")) + ": " +
                             json.dumps(entry.get("result", {}))})
    return messages


def _post_json(url, payload, headers, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class OpenAICompatibleLLM:
    name = "openai"

    def __init__(self, config):
        self.config = config

    def decide(self, observation):
        base = self.config["openai_base_url"].rstrip("/")
        url = base if base.endswith("/chat/completions") else base + "/chat/completions"
        headers = {}
        if self.config.get("openai_api_key"):
            headers["Authorization"] = "Bearer " + self.config["openai_api_key"]
        payload = {"model": self.config["openai_model"],
                   "messages": _build_messages(observation, True),
                   "tools": TOOL_DEFS, "tool_choice": "auto", "temperature": 0}
        data = _post_json(url, payload, headers)
        message = data["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        if calls:
            fn = calls[0].get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args) if args.strip() else {}
            action = _normalize_action({"tool": fn.get("name"), "args": args,
                                        "_tool_call_id": calls[0].get("id")})
            return action
        return _normalize_action(_extract_json_action(message.get("content", "")))


class OllamaLLM:
    name = "ollama"

    def __init__(self, config):
        self.config = config

    def decide(self, observation):
        base = self.config["ollama_base_url"].rstrip("/")
        url = base if base.endswith("/api/chat") else base + "/api/chat"
        payload = {"model": self.config["ollama_model"],
                   "messages": _build_messages(observation, False),
                   "tools": TOOL_DEFS, "stream": False,
                   "options": {"temperature": 0}}
        data = _post_json(url, payload, {})
        message = data.get("message", {})
        calls = message.get("tool_calls") or []
        if calls:
            fn = calls[0].get("function", {})
            return _normalize_action({"tool": fn.get("name"),
                                      "args": fn.get("arguments") or {}})
        return _normalize_action(_extract_json_action(message.get("content", "")))


def create_llm_client(config=None):
    cfg = config or load_config()
    provider = cfg.get("provider", "stub")
    if provider in ("openai", "openai-compatible", "openai_compatible"):
        return OpenAICompatibleLLM(cfg)
    if provider == "ollama":
        return OllamaLLM(cfg)
    if provider in ("stub", "fake", "offline", "none", ""):
        return StubLLM()
    raise ValueError(f"unknown LLM_PROVIDER {provider!r}")


def create_llm_client_safe(config=None):
    """Factory that falls back to the stub on bad configuration (the agent
    logs this recovery); never silently hides a working live provider."""
    try:
        return create_llm_client(config), None
    except Exception as exc:
        return StubLLM(), str(exc)
