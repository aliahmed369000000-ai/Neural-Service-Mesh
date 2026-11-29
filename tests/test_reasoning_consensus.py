import unittest

from ai import mesh_task_protocol as mt


def _r(answer, provider="groq", live=True, ok=True, **kw):
    return {"ok": ok, "live_llm": live, "provider": provider, "answer": answer, **kw}


class ReasoningConsensusTests(unittest.TestCase):
    def test_majority_consensus_and_dissent(self):
        out = mt.merge_reasoning_results([
            _r("القرار: نفّذ اختبار E2E على العقدتين. الأسباب: x"),
            _r("القرار: نفّذ اختبار E2E على العقدتين الآن. الأسباب: y", provider="openai"),
            _r("القرار: أجّل الاختبار حتى الصيانة. الأسباب: z", provider="gemini"),
        ])
        self.assertTrue(out["consensus_reached"])
        self.assertEqual(out["consensus_size"], 2)
        self.assertEqual(out["nodes_voted"], 3)
        self.assertEqual(len(out["dissent"]), 1)
        self.assertIn("اختبار", out["consensus_decision"])

    def test_no_majority_means_no_consensus(self):
        out = mt.merge_reasoning_results([
            _r("القرار: ألف باء جيم"), _r("القرار: سين صاد عين"),
        ])
        self.assertFalse(out["consensus_reached"])
        self.assertEqual(out["agreement_ratio"], 0.5)

    def test_non_live_and_failed_nodes_do_not_vote(self):
        out = mt.merge_reasoning_results([
            _r("القرار: نفّذ", provider="ckg_synthesis", live=False),
            {"ok": False, "error": "live_llm_unavailable"},
        ])
        self.assertFalse(out["ok"])
        self.assertEqual(out["nodes_voted"], 0)
        self.assertIn("live_llm_unavailable", out["errors"])

    def test_empty_input(self):
        out = mt.merge_reasoning_results([])
        self.assertFalse(out["ok"])
        self.assertFalse(out["consensus_reached"])


if __name__ == "__main__":
    unittest.main()
