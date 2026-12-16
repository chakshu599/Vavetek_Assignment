"""Offline tests (stubbed LLM). Run: python -m unittest discover -s tests -v"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nav_agent.agent import JsonLineLogger, NavigationAgent  # noqa: E402
from nav_agent.generator import RouteGenerator  # noqa: E402
from nav_agent.validation import validate_waypoints  # noqa: E402
import run as cli  # noqa: E402

SCHEMA = ROOT / "schema" / "result.schema.json"


def assert_schema(case, result):
    try:
        import jsonschema
    except ImportError:
        case.skipTest("jsonschema not installed")
    jsonschema.validate(result, json.loads(SCHEMA.read_text()))


class ScriptedLLM:
    """Fake LLM returning a predetermined sequence of tool choices."""

    def __init__(self, actions):
        self.actions = list(actions)
        self.calls = 0

    def decide(self, observation):
        self.calls += 1
        if not self.actions:
            raise RuntimeError("script exhausted")
        return self.actions.pop(0)


class AgentTests(unittest.TestCase):
    def run_agent(self, scene, request, session=None, llm=None):
        tmp = tempfile.mkdtemp()
        logger = JsonLineLogger(Path(tmp) / "log.jsonl")
        agent = NavigationAgent(scene, request, session_path=session,
                                llm_client=llm, logger=logger)
        return agent.run(), agent, logger

    def scene_constraints(self, name):
        data = json.loads((ROOT / "datasets" / name).read_text())
        return {"bounds_min": data["bounds"]["min"],
                "bounds_max": data["bounds"]["max"], "start": data["start"],
                "goal": data["goal"], "max_altitude": data["max_altitude"],
                "max_distance": data["max_distance"],
                "clearance": data["clearance"], "obstacles": data["obstacles"]}

    def test_successful_run_case_a(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result.json"
            code = cli.main(["--scene", str(ROOT / "datasets/case_a.json"),
                             "--request", "Find three routes and recommend the shortest.",
                             "--out", str(out)])
            self.assertEqual(code, 0)
            result = json.loads(out.read_text())
        assert_schema(self, result)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["routes"]), 3)
        self.assertEqual(result["recommended_route_id"], "R1")
        self.assertLessEqual(result["attempts"], 12)
        lengths = [r["length_m"] for r in result["routes"]]
        self.assertEqual(lengths, sorted(lengths))
        for route in result["routes"]:
            self.assertEqual(route["waypoints"][0], [1, 5, 2])
            self.assertEqual(route["waypoints"][-1], [9, 5, 2])
            self.assertTrue(all(z <= 9 for _, _, z in route["waypoints"]))

    def test_invalid_route_rejected(self):
        c = self.scene_constraints("case_a.json")
        direct = validate_waypoints([[1, 5, 2], [9, 5, 2]], c)
        self.assertFalse(direct["valid"])
        self.assertIn("obstacle_clearance", direct["failed_checks"])
        result, _, _ = self.run_agent(str(ROOT / "datasets/case_a.json"),
                                      "Find three routes and recommend the shortest.")
        rejected = result.get("rejected_routes", [])
        self.assertTrue(any("obstacle_clearance" in r["failed_checks"]
                            for r in rejected))
        self.assertNotIn([[1, 5, 2], [9, 5, 2]],
                         [r["waypoints"] for r in result["routes"]])

    def test_infeasible_case_c(self):
        result, _, _ = self.run_agent(str(ROOT / "datasets/case_c.json"),
                                      "Find three routes and recommend the shortest.")
        assert_schema(self, result)
        self.assertEqual(result["status"], "infeasible")
        self.assertEqual(result["routes"], [])
        self.assertIsNone(result["recommended_route_id"])
        self.assertEqual(result["shortfall"]["kind"], "proven")
        self.assertEqual(result["shortfall"]["code"], "WALL_SEPARATES_START_GOAL")

    def test_malformed_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{ this is not json")
            out = Path(tmp) / "result.json"
            code = cli.main(["--scene", str(bad),
                             "--request", "Find three routes.",
                             "--out", str(out)])
            self.assertEqual(code, 0)
            result = json.loads(out.read_text())
        assert_schema(self, result)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error"]["code"], "MALFORMED_INPUT")
        self.assertIsNone(result["constraints_applied"])
        self.assertIsNone(result["preference"])

    def test_simulated_tool_failure_retries(self):
        original = RouteGenerator.generate
        calls = {"n": 0}

        def flaky(self, strategy="all", seed_variant=0):
            calls["n"] += 1
            if calls["n"] <= 2:
                raise RuntimeError("simulated generator failure")
            return original(self, strategy=strategy, seed_variant=seed_variant)

        RouteGenerator.generate = flaky
        try:
            result, _, logger = self.run_agent(
                str(ROOT / "datasets/case_a.json"),
                "Find three routes and recommend the shortest.")
        finally:
            RouteGenerator.generate = original
        self.assertEqual(result["status"], "ok")
        failures = [e for e in logger.events if e["event"] == "tool_failure"]
        self.assertGreaterEqual(len(failures), 2)

    def test_agent_follows_llm_tool_choices(self):
        llm = ScriptedLLM([
            {"tool": "update_constraints", "args": {"delta": {}}},
            {"tool": "generate_routes", "args": {"strategy": "north"}},
            {"tool": "generate_routes", "args": {"strategy": "all"}},
            {"tool": "finish", "args": {"summary": "done"}},
        ])
        result, agent, _ = self.run_agent(
            str(ROOT / "datasets/case_a.json"),
            "Find three routes and recommend the shortest.", llm=llm)
        self.assertEqual(agent.strategies_tried, ["north", "all"])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["attempts"], 2)

    def test_session_case_b_then_clearance(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = str(Path(tmp) / "session.json")
            scene = str(ROOT / "datasets/case_a.json")
            ra, _, _ = self.run_agent(
                scene, "Find three routes and recommend the shortest.",
                session=session)
            self.assertEqual(ra["status"], "ok")
            rb, _, _ = self.run_agent(
                scene, "Use case B obstacles and limit altitude to 4 m.",
                session=session)
            assert_schema(self, rb)
            self.assertEqual(rb["status"], "ok")
            self.assertEqual(rb["constraints_applied"]["obstacle_ids"], ["O1", "O2"])
            self.assertEqual(rb["constraints_applied"]["max_altitude"], 4)
            self.assertEqual(rb["preference"], "shortest")  # retained
            rc, _, _ = self.run_agent(
                scene,
                "Now find the route with the greatest clearance among the feasible routes.",
                session=session)
            assert_schema(self, rc)
            self.assertEqual(rc["status"], "ok")
            self.assertEqual(rc["preference"], "clearance")
            self.assertEqual(rc["constraints_applied"]["max_altitude"], 4)
            self.assertEqual(rc["constraints_applied"]["obstacle_ids"], ["O1", "O2"])
            clearances = [r["min_clearance_m"] for r in rc["routes"]]
            self.assertEqual(clearances, sorted(clearances, reverse=True))
            for route in rc["routes"]:
                self.assertTrue(all(z <= 4 for _, _, z in route["waypoints"]))


if __name__ == "__main__":
    unittest.main()
