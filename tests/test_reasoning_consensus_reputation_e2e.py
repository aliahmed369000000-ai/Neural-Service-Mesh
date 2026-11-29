import asyncio
import json
import os
import unittest

from ai.node_launcher import handle_control_task

ANS = {
    "n1": "القرار: نفّذ اختبار E2E على العقدتين",
    "n2": "القرار: نفّذ اختبار E2E على العقدتين الآن",
    "n3": "القرار: أجّل الاختبار حتى الصيانة",
}


class FakeMesh:
    node_id = "self"

    def __init__(self):
        self.rep = {}

    def _load_state(self):
        return {"nodes": {k: {"host": f"{k}.x", "port": 443, "status": "online", "public_key": "PK"} for k in ANS}}

    def _public_key_for_id(self, node_id):
        return b"PK"

    async def dispatch_mesh_task(self, host, port, kind, payload, target_id=None, timeout=15):
        return {"ok": True, "result": {"ok": True, "live_llm": True, "provider": f"p_{target_id}", "answer": ANS[target_id]}}

    def update_reputation(self, node_id, delta=1, reason=""):
        self.rep[node_id] = self.rep.get(node_id, 0) + delta


class Req:
    def __init__(self, node, body):
        self.app = {"node": node}
        self.headers = {"X-NSM-Control-Token": "t"}
        self.body = body

    async def json(self):
        return self.body


class E2E(unittest.TestCase):
    def setUp(self):
        os.environ["NSM_CONTROL_TOKEN"] = "t"

    def tearDown(self):
        os.environ.pop("NSM_CONTROL_TOKEN", None)

    def test_consensus_rewards_majority_only(self):
        node = FakeMesh()
        resp = asyncio.run(handle_control_task(Req(node, {
            "kind": "reasoning_benchmark", "targets": ["n1", "n2", "n3"], "dry_run": False,
            "parameters": {"prompt": "هل نختبر؟", "require_live": True},
        })))
        agg = json.loads(resp.body)["aggregate"]
        self.assertTrue(agg["consensus"]["consensus_reached"])
        self.assertEqual(agg["reputation_updates"], {"n1": 1, "n2": 1})
        self.assertEqual(node.rep, {"n1": 1, "n2": 1})


if __name__ == "__main__":
    unittest.main()
