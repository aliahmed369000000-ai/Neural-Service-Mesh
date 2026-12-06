# -*- coding: utf-8 -*-
"""قاطع الدائرة في المُنسِّق: عامل يفشل متتالياً يُعزل مؤقتاً ثم يُختبر ويتعافى."""
import asyncio

from ai.mesh_job_orchestrator import MeshJobOrchestrator

PEERS = [{"id": f"w{i}", "host": f"h{i}", "port": i, "capabilities": ["text"]} for i in (1, 2, 3)]


class FakeNode:
    node_id = "orch"

    def __init__(self, dead=()):
        self.dead = set(dead)

    def _get_active_peers_list(self, require_capabilities=None):
        return list(PEERS)

    def get_reputation(self, p=None):
        return {"score": 0}

    async def request_from_peer(self, host, port, kind, data, timeout=12.0):
        if host in self.dead:
            raise ConnectionError("down")
        return {"ok": True, "acked": True, "result": {"ok": True}, "mode": "rpc"}


def _orch(node, monkeypatch, threshold="2", cooldown="60"):
    monkeypatch.setenv("NSM_ORCH_BREAKER_THRESHOLD", threshold)
    monkeypatch.setenv("NSM_ORCH_BREAKER_COOLDOWN_S", cooldown)
    return MeshJobOrchestrator(node)


def _hit(orch, pid, n=1):
    w = next(p for p in PEERS if p["id"] == pid)
    worker = {"peer_id": w["id"], "host": w["host"], "port": w["port"]}
    for _ in range(n):
        asyncio.run(orch._dispatch_one(worker, "k", {}, 1.0))


def _ids(orch, n=5):
    return [w["peer_id"] for w in orch._rank_workers(max_workers=n)]


def test_breaker_opens_after_threshold_and_excludes_worker(monkeypatch):
    o = _orch(FakeNode(dead={"h1"}), monkeypatch)
    _hit(o, "w1")
    assert "w1" in _ids(o) and not o.breaker_status()
    _hit(o, "w1")
    assert "w1" in o.breaker_status()
    assert _ids(o)[-1] == "w1"                  # يُؤخَّر إلى آخر القائمة
    assert "w1" not in _ids(o, n=2) and set(_ids(o, n=2)) == {"w2", "w3"}


def test_success_resets_consecutive_counter(monkeypatch):
    node = FakeNode(dead={"h1"})
    o = _orch(node, monkeypatch)
    _hit(o, "w1")
    node.dead.clear()
    _hit(o, "w1")          # نجاح يصفّر العدّاد
    node.dead.add("h1")
    _hit(o, "w1")          # فشل واحد فقط بعد التصفير
    assert not o.breaker_status()


def test_half_open_probe_after_cooldown_and_backoff(monkeypatch):
    node = FakeNode(dead={"h1"})
    o = _orch(node, monkeypatch, cooldown="60")
    _hit(o, "w1", 2)
    first = o._breakers["w1"]["until"]
    o._breakers["w1"]["until"] = 0.0           # انقضت المهلة ⇒ نصف مفتوح
    assert "w1" in _ids(o)
    _hit(o, "w1", 2)                            # الاختبار فشل ⇒ يُفتح بمهلة مضاعفة
    assert o._breakers["w1"]["opens"] == 2
    assert o._breakers["w1"]["until"] - first > 60
    node.dead.clear()
    o._breakers["w1"]["until"] = 0.0
    _hit(o, "w1")                               # اختبار ناجح ⇒ يُغلق كلياً
    assert o._breakers["w1"] == {"fails": 0, "opens": 0, "until": 0.0}


def test_fail_open_when_all_workers_tripped(monkeypatch):
    o = _orch(FakeNode(dead={"h1", "h2", "h3"}), monkeypatch)
    for pid in ("w1", "w2", "w3"):
        _hit(o, pid, 2)
    assert len(o.breaker_status()) == 3
    assert set(_ids(o, n=2)) <= {"w1", "w2", "w3"} and len(_ids(o, n=2)) == 2  # لا شلل


def test_non_retryable_errors_do_not_trip(monkeypatch):
    node = FakeNode()

    async def dup(host, port, kind, data, timeout=12.0):
        return {"ok": True, "result": {"ok": False, "error": "duplicate_rejected"}}
    node.request_from_peer = dup
    o = _orch(node, monkeypatch)
    _hit(o, "w1", 5)
    assert not o.breaker_status()


def test_threshold_zero_disables(monkeypatch):
    o = _orch(FakeNode(dead={"h1"}), monkeypatch, threshold="0")
    _hit(o, "w1", 6)
    assert not o.breaker_status() and "w1" in _ids(o)


def test_peer_key_not_exchanged_is_client_side_and_never_trips_breaker(monkeypatch):
    """خطأ إعداد في العميل (المفتاح لم يُتبادل) لا يُنسب للعامل: لا قاطع ولا إعادة ولا سمعة."""
    from ai.mesh_job_orchestrator import NON_RETRYABLE_ERRORS
    assert "peer_key_not_exchanged" in NON_RETRYABLE_ERRORS
    node = FakeNode()
    calls = []

    async def no_key(host, port, kind, data, timeout=12.0):
        calls.append(host)
        return {"ok": False, "mode": "rpc", "acked": False, "result": None, "error": "peer_key_not_exchanged"}
    node.request_from_peer = no_key
    o = _orch(node, monkeypatch)
    _hit(o, "w1", 6)
    _hit(o, "w2", 6)
    assert not o.breaker_status()
    assert set(_ids(o)) == {"w1", "w2", "w3"}
    r = asyncio.run(o.submit_job("k", {}, n_workers=2, retry_failed=3, timeout_per_task=1.0,
                                 worker_list=[{"peer_id": "w1", "host": "h1", "port": 1},
                                              {"peer_id": "w2", "host": "h2", "port": 2}]))
    assert r["ok"] is False and r.get("retries_done", 0) == 0
