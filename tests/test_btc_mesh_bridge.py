# -*- coding: utf-8 -*-
"""اختبارات جسر Bitcoin ↔ LivingMesh بعقدة mesh وهمية (بلا شبكة)."""
from __future__ import annotations

import asyncio
import unittest

from ai import btc_p2p as bp
from ai.btc_mesh_bridge import BtcMeshBridge
from tests.test_btc_p2p import FakePeer, _tx_bytes, mine_regtest_block


class FakeMesh:
    def __init__(self, node_id="n1", peers=()):
        self.node_id = node_id
        self.peers = list(peers)
        self.sent = []
        self.requests = []

    def _get_active_peers_list(self):
        return self.peers

    async def send_to_peer(self, host, port, kind, data, hops=0):
        self.sent.append((host, port, kind, data))
        return True

    async def request_from_peer(self, host, port, kind, data, timeout=15.0, expect_result_kind=None):
        self.requests.append((host, port, kind, data, expect_result_kind))
        return {"ok": True, "result": {"ok": True, "txid": "x"}}


PEERS = [{"id": "n2", "host": "h2", "port": 1}, {"id": "n3", "host": "h3", "port": 2},
         {"id": "n1", "host": "self", "port": 3}]


class TestBridgeEvents(unittest.IsolatedAsyncioTestCase):
    async def test_publish_strips_block_hex_and_skips_self(self):
        mesh = FakeMesh(peers=PEERS)
        bridge = BtcMeshBridge(mesh, None)
        self.assertIs(mesh._btc_bridge, bridge)
        sent = await bridge.publish_event("block", {"hash": "a" * 64, "hex": "ff" * 10})
        self.assertEqual(sent, 2)
        self.assertEqual({m[0] for m in mesh.sent}, {"h2", "h3"})
        self.assertNotIn("hex", mesh.sent[0][3]["data"])
        await bridge.publish_event("tx", {"txid": "b" * 64, "hex": "00ff"})
        self.assertEqual(mesh.sent[-1][3]["data"]["hex"], "00ff")
        await bridge.publish_event("tx", {"txid": "c" * 64, "hex": "00" * 60_000})
        self.assertNotIn("hex", mesh.sent[-1][3]["data"])

    async def test_publish_rate_limited(self):
        mesh = FakeMesh(peers=PEERS)
        bridge = BtcMeshBridge(mesh, None)
        for i in range(50):
            await bridge.publish_event("tx", {"txid": f"{i:064x}"})
        self.assertEqual(bridge.stats["events_published"], 20)
        self.assertEqual(bridge.stats["events_dropped"], 30)

    async def test_receive_event_dedupes_and_validates(self):
        bridge = BtcMeshBridge(FakeMesh(), None)
        ev = {"event": "tx", "data": {"txid": "d" * 64, "hex": "00"}}
        self.assertEqual(bridge.receive_event(ev, "n2"), {"ok": True, "duplicate": False})
        self.assertTrue(bridge.receive_event(ev, "n3")["duplicate"])
        self.assertFalse(bridge.receive_event({"data": {"txid": "short"}}, "n2")["ok"])
        self.assertFalse(bridge.receive_event("junk", "n2")["ok"])
        self.assertEqual(len(bridge.remote_events), 1)
        self.assertNotIn("hex", bridge.remote_events[0])


class TestBridgeSubmit(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.peer = FakePeer()
        await self.peer.start()
        self.gw = bp.BitcoinGateway("regtest", max_outbound=1, peers=[f"127.0.0.1:{self.peer.port}"])
        await self.gw.start()
        await asyncio.wait_for(self.peer.ready.wait(), 5)
        for _ in range(100):
            if self.gw.status()["peers_ready"]:
                break
            await asyncio.sleep(0.05)

    async def asyncTearDown(self):
        await self.gw.stop()
        await self.peer.stop()

    async def test_submit_refused_by_default(self):
        bridge = BtcMeshBridge(FakeMesh(), self.gw, allow_submit=False)
        rep = await bridge.handle_submit({"type": "tx", "hex": _tx_bytes(b"\x01" * 32, 0, 5).hex()}, "n2")
        self.assertEqual(rep, {"ok": False, "error": "mesh_submit_disabled"})
        self.assertEqual(self.gw.stats["tx_broadcast"], 0)

    async def test_submit_tx_and_block_when_enabled(self):
        bridge = BtcMeshBridge(FakeMesh(), self.gw, allow_submit=True)
        raw = _tx_bytes(b"\x02" * 32, 0, 5)
        rep = await bridge.handle_submit({"type": "tx", "hex": raw.hex()}, "n2")
        self.assertTrue(rep["ok"])
        inv = bp.parse_inv(await self.peer.expect("inv"))
        self.assertEqual(inv[0][0], bp.MSG_TX)
        await self.peer.send("sendheaders")                    # القرين يطلب إعلان الكتل بـ headers
        await self.peer.send("ping", b"12345678")
        await self.peer.expect("pong")
        rep = await bridge.handle_submit({"type": "block", "hex": mine_regtest_block().hex()}, "n2")
        self.assertTrue(rep["ok"], rep)
        await self.peer.expect("headers")

    async def test_submit_validation(self):
        bridge = BtcMeshBridge(FakeMesh(), self.gw, allow_submit=True)
        self.assertEqual((await bridge.handle_submit({"type": "x", "hex": "00"}))["error"], "bad_submit")
        self.assertEqual((await bridge.handle_submit({"type": "tx"}))["error"], "bad_submit")
        self.assertFalse((await bridge.handle_submit({"type": "tx", "hex": "00"}))["ok"])
        nogw = BtcMeshBridge(FakeMesh(), None, allow_submit=True)
        self.assertEqual((await nogw.handle_submit({"type": "tx", "hex": "00"}))["error"], "no_btc_gateway_on_this_node")

    async def test_submit_via_mesh_uses_rpc(self):
        mesh = FakeMesh()
        bridge = BtcMeshBridge(mesh, None)
        out = await bridge.submit_via_mesh("gw", 9, "tx", "00")
        self.assertTrue(out["ok"])
        self.assertEqual(mesh.requests[0][2:], ("btc_submit", {"type": "tx", "hex": "00"}, "btc_submit_ack"))


if __name__ == "__main__":
    unittest.main()
