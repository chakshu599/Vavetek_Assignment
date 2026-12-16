# Autonomous 3D Navigation AI Agent — VAVETEK Assignment

An LLM-driven agent that interprets a natural-language request, calls
deterministic tools to generate and validate drone routes in a bounded 3D
space with axis-aligned box obstacles, retries with other strategies when
routes are invalid, and recommends the best valid route. Route generation,
lengths, clearances and validation are **always** computed by deterministic
code — the LLM only chooses tools and proposes constraint changes.

## Setup

Requires Python 3.10+. There are **no third-party runtime dependencies**
(standard library only), so there is nothing to install:

```bash
python3 --version
```

Optional: copy `.env.example` to `.env` and configure a live LLM provider
(see [LLM configuration](#llm-configuration)). Never commit real keys.

## Run

```bash
python run.py --scene datasets/case_a.json \
    --request "Find three routes and recommend the shortest." \
    --out result.json
```

Exit code is `0` whenever a result file was written — including
`infeasible` and `error` results. Every run appends JSON lines (one event
per line: LLM decisions, tool calls, validation outcomes, retries, final
decision) to `logs/agent.jsonl`. No API keys are ever logged.

### Required public-case runs (already in `results/`)

```bash
rm -f session.json
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out results/result_A.json --session session.json
python run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." --out results/result_B.json --session session.json
python run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." --out results/result_B_clearance.json --session session.json
python run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --out results/result_C.json
```

The three `--session` calls share state: the second call adopts the case-B
obstacle set (resolved to `case_b.json` in the scene folder) and the 4 m
altitude cap while retaining every other constraint; the third only changes
the preference to `clearance`. Case C reports `infeasible` (proven: the
wall spans the whole cross-section).

### Session semantics

`--session session.json` persists the full constraint set (bounds, start,
goal, altitude/distance/clearance limits, obstacle geometry, preference)
between calls. If the file exists it is loaded and the new request changes
only what it mentions; otherwise state starts from `--scene`. Sessions are
saved after every non-error result.

## Test

```bash
python -m unittest discover -s tests -v
```

Offline, using a stubbed/scripted LLM. Covers: a successful run (case A),
an invalid (direct) route being rejected, the infeasible scene (case C),
malformed input, a simulated tool failure with bounded retries, the agent
following LLM tool choices, and the session sequence A → B → clearance.
Results are validated against `schema/result.schema.json` when the
`jsonschema` package is available.

## LLM configuration

Selected by the single setting `LLM_PROVIDER` (environment variable or
`.env`), with no code changes:

| `LLM_PROVIDER` | Meaning | Variables |
|---|---|---|
| `stub` (default) | Offline deterministic stub LLM speaking the same tool-call protocol; also the fallback when a live LLM fails after 3 retries | — |
| `openai` | Any OpenAI-compatible `/chat/completions` endpoint (native tool calls, JSON-action fallback) | `OPENROUTER_BASE_URL`, `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` (or legacy `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL`) |
| `ollama` | Local Ollama `/api/chat` model | `OLLAMA_BASE_URL`, `OLLAMA_MODEL` |

Each turn the LLM returns exactly one tool call (`update_constraints`,
`generate_routes`, `check_infeasibility`, or `finish`). The controller
validates the action, executes it with at most 3 retries, enforces the
12-attempt limit, and — if the LLM finishes prematurely — escalates through
remaining strategies before finalising, so honesty guarantees never depend
on the model behaving perfectly.

## Architecture

```mermaid
flowchart TD
    U[User request + scene JSON] --> A[Agent controller<br/>run.py / NavigationAgent]
    S[Session file<br/>constraints state] --> A
    A -->|observation: request + constraints + tool history| L{LLM<br/>openai / ollama / stub}
    L -->|one tool call per turn| A
    A --> T1[update_constraints<br/>validate + apply delta]
    A --> T2[generate_routes<br/>deterministic generator]
    A --> T3[check_infeasibility<br/>proven-only checker]
    A --> T4[finish]
    T2 --> V{Deterministic validation<br/>segment-wise clearance, bounds,<br/>altitude, distance, metrics}
    V -->|valid| P[Candidate pool]
    V -->|invalid| R[Rejected routes + failed checks]
    P -->|distinct ≥1.5 m, ranked| F[Result JSON<br/>status ok/partial/infeasible/not_found/error]
    T3 -->|proven| F
    R --> F
    A --> LG[logs/agent.jsonl<br/>JSONL events]
    F --> S
```

Workflow per request: (1) LLM proposes a constraint delta
(`update_constraints`); the controller sanitises it (unknown obstacles,
invalid numbers are skipped and logged; `use_case` resolves to
`case_<x>.json` beside `--scene`). (2) LLM calls `generate_routes` with a
strategy; one attempt = one generator call plus validation of all returned
candidates. (3) If nothing valid was found, `check_infeasibility` decides
whether infeasibility is *proven* or merely not found. (4) On `finish`
(or premature finish), candidates are de-duplicated, ranked (shortest:
length ↑, then clearance ↓; clearance: clearance ↓, then length ↑; ties
within 0.001 m, then fewer waypoints, then lexicographic order), filtered
to 3 mutually distinct routes (both-directions sampled Hausdorff ≥ 1.5 m;
selection first tries a stricter 1.6 m margin), and written with computed
metrics.

The deterministic generator combines: the direct route, a visibility graph
over clearance-expanded obstacle corners/edges/face-centres with forced-via
variants, a 0.5 m grid A\* (shortest, clearance-seeking, and
penalty-diversified searches), and grid forced-via corridor routes
(north/south/over/under/gap). Candidates are shortcut-smoothed with exact
segment–box clearance checks before validation.

## Output statuses

| status | routes | shortfall |
|---|---|---|
| `ok` | 3 distinct valid | — |
| `partial` | 1–2 | `budget_exhausted` (after escalating strategies) |
| `infeasible` | 0 | `proven` (`WALL_SEPARATES_START_GOAL`, `START_OR_GOAL_INVALID`, or `DISTANCE_LIMIT`) |
| `not_found` | 0 | `budget_exhausted` |
| `error` | 0 | `error` object (`MALFORMED_INPUT`, `TOOL_FAILURE`, …) |

Only routes that passed the agent's own segment-wise validation appear in
`routes`; rejected candidates are listed in `rejected_routes` with their
failed checks. `length_m` / `min_clearance_m` are computed from the exact
output waypoints and reported to 3 decimals.

## Project structure

```
run.py                  CLI entry point (one command)
nav_agent/
  agent.py              agent loop, session state, retries, statuses, logging
  llm.py                providers: OpenAI-compatible, Ollama, stub (+ tool defs)
  interpret.py          deterministic NL -> constraint-delta parser (stub/fallback)
  generator.py          deterministic route generation (visibility + grid A*)
  validation.py         segment validation, metrics, distinctness, ranking
  feasibility.py        proven-infeasibility proofs only
  geometry.py           point/segment/box distances, sampling
datasets/               case_a.json, case_b.json, case_c.json
examples/  schema/      sample result, result JSON schema
results/                result_A.json, result_B.json, result_B_clearance.json, result_C.json
logs/                   agent.jsonl (sample run events)
tests/                  offline unittest suite (stubbed LLM)
.env.example            template for LLM provider config
requirements.txt        optional jsonschema for schema validation
```

## Files not tracked by git (`.gitignore`)

The following are intentionally **not** committed — they contain secrets,
runtime state, or generated output:

| File / pattern | Reason ignored |
|---|---|
| `.env` | Contains your real API keys (see `.env.example` for the template) |
| `__pycache__/` | Python bytecode cache |
| `*.pyc` | Compiled Python files |
| `*.tmp` | Temporary files |
| `session.json` | Runtime session state kept between `--session` calls; regenerate it by running the required sequence with `rm -f session.json` first |

Copy `.env.example` to `.env` and fill in your keys before using a live provider. Never commit `.env`.


## Assumptions and known limitations

- The drone is a point; routes are straight segments between waypoints
  (≤ 30), first = start, last = goal. Bounds/altitude constrain every
  segment point (checked exactly via convexity + segment–box distance).
- Segment–box distance minimises a convex function of the segment
  parameter (ternary search + intersection test), accurate well within the
  ±0.01 m reporting tolerance; validation tolerance is 1e-6 m.
- Distinctness uses points sampled every 0.02 m from one route against the
  other polyline in both directions, per spec; selection prefers ≥ 1.6 m.
- The preferred pool requires clearance ≥ required + 0.05 m; exact-grazing
  routes (e.g. B's zero-width gap at exactly 0.5 m from both obstacles) are
  only used to fill the set when no safer distinct routes exist.
- With no obstacles, `min_clearance_m` is reported as the bounds diagonal
  (clearance is unbounded).
- *Proven* infeasibility is only claimed for rigorous reasons: invalid
  start/goal, straight-line distance over the limit, or a single obstacle
  whose clearance-inflated slab spans the whole allowed cross-section
  between start and goal. Anything else after the attempt budget is
  honestly reported as `not_found` / `partial (budget_exhausted)`.
- Grid A\* uses a 0.5 m step (coarser for very large scenes); visibility
  candidates cover most open corridors, and final routes are always
  re-validated exactly, so grid resolution affects optimality, not validity.
- The stub provider (default) is a deterministic stand-in speaking the same
  tool-call protocol, so the full pipeline runs offline and the tests pass
  without keys. Set `LLM_PROVIDER=openai` or `ollama` for a live model; if
  it fails after 3 retries the agent recovers with the deterministic
  interpreter/policy and logs the recovery.
- One call may return many candidates (per spec, one attempt = one
  generator call + validation), so successful runs typically use 1 attempt.
