# -*- coding: utf-8 -*-
"""تسليم الطلبات والإعلانات: بثّ قبل الاتصال، و notfound، وانقطاع القرين (أقران وهميون محليون)."""
from __future__ import annotations

import asyncio
import unittest

from ai import btc_p2p as bp
from tests.test_btc_p2p import FakePeer, _tx_bytes, mine_regtest_block


async def _next(peer: FakePeer, cmd: str) -> bytes:
    while True:
        got, payload = await asyncio.wait_for(peer.received.get(), 5)
        if got == cmd:
            return payload


async def _until(cond):
    for _ in range(500):
        if cond():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("timeout")


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.a, self.b = FakePeer(), FakePeer()
        await self.a.start()
        await self.b.start()
        self.gws = []

    async def asyncTearDown(self):
        for gw in self.gws:
            await gw.stop()
        await self.a.stop()
        await self.b.stop()

    async def _gateway(self, *peers):
        gw = bp.BitcoinGateway("regtest", peers=[f"127.0.0.1:{p.port}" for p in peers], max_outbound=len(peers))
        self.gws.append(gw)
        await gw.start()
        return gw

    async def _connected(self, *peers):
        gw = await self._gateway(*peers)
        await _until(lambda: len(gw._ready_peers()) == len(peers))
        return gw

    async def test_broadcast_before_any_peer_is_announced_on_ready(self):
        gw = bp.BitcoinGateway("regtest", peers=[f"127.0.0.1:{self.a.port}"], max_outbound=1)
        self.gws.append(gw)
        tx = _tx_bytes(b"\x01" * 32, 0, 1000)
        self.assertEqual((await gw.broadcast_tx(tx.hex()))["announced_to"], 0)
        await gw.start()
        self.assertEqual(bp.parse_inv(await _next(self.a, "inv")), [(bp.MSG_TX, bp.parse_tx(tx).txid)])

    async def test_block_notfound_is_requested_from_other_peer_once_each(self):
        gw = await self._connected(self.a, self.b)
        h = bp.parse_block(mine_regtest_block()).hash()
        await self.a.send("inv", bp.build_inv([(bp.MSG_BLOCK, h)]))
        await _next(self.a, "getdata")
        await self.a.send("notfound", bp.build_inv([(bp.MSG_WITNESS_BLOCK, h)]))
        self.assertEqual(bp.parse_inv(await _next(self.b, "getdata")), [(bp.MSG_WITNESS_BLOCK, h)])
        await self.b.send("notfound", bp.build_inv([(bp.MSG_WITNESS_BLOCK, h)]))
        await _until(lambda: h not in gw._seen_block)           # لا دوران؛ ينتظر إعلاناً جديداً
        self.assertEqual(gw._block_tried, {})

    async def test_block_is_rerequested_when_peer_disconnects(self):
        await self._connected(self.a, self.b)
        h = bp.parse_block(mine_regtest_block()).hash()
        await self.a.send("inv", bp.build_inv([(bp.MSG_BLOCK, h)]))
        await _next(self.a, "getdata")
        self.a.writer.close()
        self.assertEqual(bp.parse_inv(await _next(self.b, "getdata")), [(bp.MSG_WITNESS_BLOCK, h)])

    async def test_tx_notfound_can_be_requested_again(self):
        gw = await self._connected(self.a)
        txid = bp.parse_tx(_tx_bytes(b"\x02" * 32, 0, 5)).txid
        await self.a.send("inv", bp.build_inv([(bp.MSG_TX, txid)]))
        await _next(self.a, "getdata")
        await self.a.send("notfound", bp.build_inv([(bp.MSG_WITNESS_TX, txid)]))
        await _until(lambda: txid not in gw._seen_tx)
        await self.a.send("inv", bp.build_inv([(bp.MSG_TX, txid)]))
        await _next(self.a, "getdata")


if __name__ == "__main__":
    unittest.main()
