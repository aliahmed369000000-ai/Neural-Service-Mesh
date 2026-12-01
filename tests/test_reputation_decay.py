import os
import unittest
from datetime import datetime, timedelta, timezone

from ai.living_mesh import LivingMeshNode

NOW = datetime(2026, 11, 30, tzinfo=timezone.utc)


def _ago(days):
    return (NOW - timedelta(days=days)).isoformat()


class DecayTests(unittest.TestCase):
    def setUp(self):
        os.environ.pop("NSM_REPUTATION_HALF_LIFE_DAYS", None)

    def test_half_life_halves_score(self):
        self.assertEqual(LivingMeshNode._decay_score(10, _ago(14), NOW), 5.0)
        self.assertEqual(LivingMeshNode._decay_score(8, _ago(28), NOW), 2.0)

    def test_legacy_entry_without_timestamp_unchanged(self):
        self.assertEqual(LivingMeshNode._decay_score(7, None, NOW), 7)

    def test_recent_update_no_float_noise(self):
        s = LivingMeshNode._decay_score(3, (NOW - timedelta(seconds=5)).isoformat(), NOW)
        self.assertEqual(s, 3)
        self.assertIsInstance(s, int)

    def test_disabled_by_env(self):
        os.environ["NSM_REPUTATION_HALF_LIFE_DAYS"] = "0"
        self.assertEqual(LivingMeshNode._decay_score(10, _ago(100), NOW), 10)

    def test_invalid_env_falls_back_to_default(self):
        os.environ["NSM_REPUTATION_HALF_LIFE_DAYS"] = "abc"
        self.assertEqual(LivingMeshNode._decay_score(10, _ago(14), NOW), 5.0)

    def test_garbage_timestamp_is_safe(self):
        self.assertEqual(LivingMeshNode._decay_score(4, "not-a-date", NOW), 4)

    def test_old_node_loses_to_fresh_active_node(self):
        old = LivingMeshNode._decay_score(40, _ago(70), NOW)   # 5 أنصاف أعمار
        fresh = LivingMeshNode._decay_score(3, _ago(1), NOW)
        self.assertLess(old, fresh)

    def tearDown(self):
        os.environ.pop("NSM_REPUTATION_HALF_LIFE_DAYS", None)


if __name__ == "__main__":
    unittest.main()


class Rep01KneeTests(unittest.TestCase):
    @staticmethod
    def _r(score):
        return LivingMeshNode._rep01({"score": score, "events": [1]})

    def test_linear_up_to_knee_unchanged(self):
        self.assertEqual(self._r(50), 0.5)
        self.assertEqual(self._r(80), 0.8)

    def test_continuous_and_strictly_increasing_above_knee(self):
        xs = [self._r(s) for s in (80, 85, 100, 150, 300, 1000)]
        self.assertTrue(all(a < b for a, b in zip(xs, xs[1:])), xs)
        self.assertLess(self._r(79.9999) , self._r(80.0001))

    def test_bounded_below_one_and_distinguishes_high_scores(self):
        self.assertLess(self._r(300), 1.0)
        self.assertLessEqual(self._r(1000), 1.0)   # عند قيم هائلة يتشبّع float عند 1.0 (مقبول)
        self.assertGreater(self._r(300) - self._r(150), 1e-5)

    def test_non_finite_and_negative(self):
        self.assertIsNone(self._r(float("inf")))
        self.assertEqual(self._r(-5), 0.0)
