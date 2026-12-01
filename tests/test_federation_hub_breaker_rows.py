# -*- coding: utf-8 -*-
"""صفوف قاطع الدائرة في صفحة الاتحاد: ترتيب، صمود أمام الأعطال، وحالة فارغة."""
import sys
import types

# صفحة الاتحاد تستورد streamlit؛ بديل خفيف يكفي لاختبار الدالة الخالصة
_stubbed = "streamlit" not in sys.modules
if _stubbed:
    sys.modules["streamlit"] = types.ModuleType("streamlit")
try:
    from ui_pages.federation_hub import breaker_rows, job_store_info  # noqa: E402
finally:
    if _stubbed:                      # لا نلوّث بقية الاختبارات ببديل streamlit
        sys.modules.pop("streamlit", None)


class _Orch:
    def __init__(self, status):
        self._s = status

    def breaker_status(self):
        return self._s


class _Health:
    def __init__(self, orch):
        self._o = orch

    def orchestrator(self):
        return self._o


class _Node:
    def __init__(self, health):
        self.health_layer = health


def test_rows_sorted_by_soonest_retry():
    node = _Node(_Health(_Orch({"slow-worker": {"retry_in_s": 300.0, "opens": 3},
                                "fast-worker": {"retry_in_s": 12.5, "opens": 1}})))
    rows = breaker_rows(node)
    assert [r["العامل"] for r in rows] == ["fast-worker", "slow-worker"]
    assert rows[0]["يعود للاختبار بعد (ث)"] == 12.5 and rows[1]["مرات الفتح المتتالية"] == 3


def test_empty_when_no_open_breakers():
    assert breaker_rows(_Node(_Health(_Orch({})))) == []


def test_empty_when_health_layer_missing_or_broken():
    assert breaker_rows(_Node(None)) == []
    assert breaker_rows(object()) == []

    class Boom:
        def orchestrator(self):
            raise RuntimeError("x")
    assert breaker_rows(_Node(Boom())) == []


def test_long_peer_id_truncated():
    rows = breaker_rows(_Node(_Health(_Orch({"x" * 40: {"retry_in_s": 1.0, "opens": 1}}))))
    assert len(rows[0]["العامل"]) == 16


def test_job_store_info_reads_orchestrator():
    class O:
        def jobs_status(self):
            return {"stored": 7, "max": 300}
    assert job_store_info(_Node(_Health(O()))) == (7, 300)


def test_job_store_info_none_when_unavailable():
    assert job_store_info(_Node(None)) is None
    assert job_store_info(object()) is None
