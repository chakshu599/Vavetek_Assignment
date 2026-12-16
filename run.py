#!/usr/bin/env python3
"""One-command entry point.

  python run.py --scene datasets/case_a.json \
      --request "Find three routes and recommend the shortest." \
      --out result.json [--session session.json]

Exit code 0 whenever a result file was written (including infeasible
and error results). Logs are appended as JSON lines to logs/agent.jsonl.
"""
import argparse
import json
import sys
from pathlib import Path

from nav_agent.agent import JsonLineLogger, NavigationAgent


def main(argv=None):
    parser = argparse.ArgumentParser(description="Autonomous 3D navigation agent")
    parser.add_argument("--scene", required=True, help="scene JSON file")
    parser.add_argument("--request", required=True, help="natural-language request")
    parser.add_argument("--out", required=True, help="result JSON file to write")
    parser.add_argument("--session", default=None,
                        help="optional session state file kept between calls")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent
    logger = JsonLineLogger(root / "logs" / "agent.jsonl")
    logger.log({"event": "run_start", "scene": args.scene,
                "request": args.request, "out": args.out,
                "session": args.session or None})
    try:
        agent = NavigationAgent(args.scene, args.request,
                                session_path=args.session, logger=logger)
        result = agent.run()
    except Exception as exc:
        logger.log({"event": "unexpected_error", "detail": str(exc)})
        result = {
            "schema_version": "1.0",
            "scene_id": Path(args.scene).stem or "unknown",
            "request": args.request,
            "status": "error",
            "preference": None,
            "constraints_applied": None,
            "routes": [],
            "recommended_route_id": None,
            "attempts": 0,
            "max_attempts": 12,
            "explanation": f"Error (OTHER): {exc}",
            "error": {"code": "OTHER", "message": str(exc)},
        }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logger.log({"event": "run_end", "status": result.get("status"),
                "attempts": result.get("attempts"),
                "out": str(out_path)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
