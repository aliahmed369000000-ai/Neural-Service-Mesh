"""
تبادل المفتاح العام تلقائياً قبل الطلب/الإرسال (علاج جذري لـ peer_key_not_exchanged)
=====================================================================================
الرصد الحيّ: العميل الذي لا يعرف المفتاح العام للعامل كان يفشل فوراً بـ peer_key_not_exchanged
(صُنّف سابقاً خطأ عميل لا يغذّي قاطع الدائرة). هنا نعالج السبب نفسه: request_from_peer/send_to_peer
تجريان مصافحة اكتشاف واحدة (peer_discovery_request المسموحة بلا مفتاح) لتعلّم مفتاح الطرف
ثم تُكملان الطلب. عقدتان حقيقيتان بمجلدَي بيانات ومنفذَين معزولَين (WebSocket فعلي).
"""
import asyncio
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

HOST = "127.0.0.1"


async def _serve(node, port):
    from aiohttp import web
    from ai.node_launcher import handle_ws
    app = web.Application()
    app["node"] = node
    app.add_routes([web.get("/ws", handle_ws)])
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, HOST, port).start()
    return runner


def _pair(tmp):
    from ai.living_mesh import LivingMeshNode
    a = LivingMeshNode(node_id="node_kx_client", host=HOST, port=8951, data_dir=str(Path(tmp) / "a"))
    b = LivingMeshNode(node_id="node_kx_worker", host=HOST, port=8952, data_dir=str(Path(tmp) / "b"))
    return a, b


def test_request_from_peer_learns_key_automatically():
    async def main(tmp):
        a, b = _pair(tmp)
        runner = await _serve(b, 8952)
        try:
            assert a._public_key_for_endpoint(HOST, 8952) is None  # لا مفتاح معروف مسبقاً
            r = await a.request_from_peer(HOST, 8952, "ping_request", {}, timeout=5.0)
            assert r.get("error") != "peer_key_not_exchanged"
            # مسار kind المحجوب بلا مفتاح: يجب ألا يفشل بسبب غياب المفتاح
            r2 = await a.request_from_peer(HOST, 8952, "sovereign_gossip", {"m": "x"}, timeout=5.0)
            assert r2.get("error") != "peer_key_not_exchanged", r2
            assert a._public_key_for_endpoint(HOST, 8952) is not None
        finally:
            await runner.cleanup()
    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(main(tmp))


def test_send_to_peer_learns_key_automatically():
    async def main(tmp):
        a, b = _pair(tmp)
        runner = await _serve(b, 8952)
        try:
            ok = await a.send_to_peer(HOST, 8952, "sovereign_gossip", {"m": "hi"})
            assert ok is True
        finally:
            await runner.cleanup()
    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(main(tmp))


def test_unreachable_peer_still_reports_key_not_exchanged_without_hanging():
    async def main(tmp):
        a, _ = _pair(tmp)
        loop = asyncio.get_event_loop()
        t0 = loop.time()
        r = await a.request_from_peer(HOST, 8999, "sovereign_gossip", {}, timeout=3.0)
        assert r["ok"] is False and r["error"] == "peer_key_not_exchanged"
        assert loop.time() - t0 < 12
        assert await a.send_to_peer(HOST, 8999, "sovereign_gossip", {}) is False
    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(main(tmp))
