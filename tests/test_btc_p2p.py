# -*- coding: utf-8 -*-
"""اختبارات بوابة Bitcoin P2P: متجهات حقيقية (genesis) + قرين وهمي محلي على regtest (بلا إنترنت)."""
from __future__ import annotations

import asyncio
import struct
import unittest

from ai import btc_p2p as bp

GENESIS_HEX = (
    "0100000000000000000000000000000000000000000000000000000000000000000000003ba3edfd7a7b12b27ac72c3e67768f61"
    "7fc81bc3888a51323a9fb8aa4b1e5e4a29ab5f49ffff001d1dac2b7c0101000000010000000000000000000000000000000000"
    "000000000000000000000000000000ffffffff4d04ffff001d0104455468652054696d65732030332f4a616e2f32303039204368"
    "616e63656c6c6f72206f6e206272696e6b206f66207365636f6e64206261696c6f757420666f722062616e6b73ffffffff0100f2"
    "052a01000000434104678afdb0fe5548271967f1a67130b7105cd6a828e03909a67962e0ea1f61deb649f6bc3f4cef38c4f35504"
    "e51ec112de5c384df7ba0b8d578a4c702b6bf11d5fac00000000")
GENESIS_HASH = "000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f"
GENESIS_TXID = "4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b"
REGTEST = bp.NETWORKS["regtest"]


def _tx_bytes(prev: bytes, idx: int, value: int, *, witness: bool = False, script_sig: bytes = b"") -> bytes:
    spk = b"\x00\x14" + b"\x11" * 20
    body = (encode := bp.encode_varint)(1) + prev + struct.pack("<I", idx) + encode(len(script_sig)) + script_sig \
        + struct.pack("<I", 0xFFFFFFFF) + encode(1) + struct.pack("<q", value) + encode(len(spk)) + spk
    if witness:
        wit = encode(2) + encode(3) + b"sig" + encode(2) + b"pk"
        return struct.pack("<i", 2) + b"\x00\x01" + body + wit + struct.pack("<I", 0)
    return struct.pack("<i", 2) + body + struct.pack("<I", 0)


def _coinbase(height: int = 1) -> bytes:
    return _tx_bytes(b"\x00" * 32, 0xFFFFFFFF, 50 * 100_000_000, script_sig=bytes([1, height]) + b"nsm")


def mine_regtest_block(prev: bytes = b"\x00" * 32, extra_txs=()) -> bytes:
    txs = [bp.parse_tx(_coinbase())] + [bp.parse_tx(t) for t in extra_txs]
    root, _ = bp.merkle_root_of([t.txid for t in txs])
    bits = REGTEST.pow_limit_bits
    target = bp.bits_to_target(bits)
    for nonce in range(1_000_000):
        hdr = struct.pack("<i32s32sIII", 1, prev, root, 1_700_000_000, bits, nonce)
        if int.from_bytes(bp.sha256d(hdr), "little") <= target:
            return hdr + bp.encode_varint(len(txs)) + b"".join(t.raw for t in txs)
    raise RuntimeError("no_nonce")


class FakePeer:
    """قرين Bitcoin وهمي يتحدث البروتوكول السلكي ويسجّل ما يصله."""

    def __init__(self):
        self.received: "asyncio.Queue[tuple[str, bytes]]" = asyncio.Queue()
        self.writer = None
        self.ready = asyncio.Event()
        self.server = None
        self.port = 0

    async def start(self):
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]

    async def stop(self):
        self.server.close()
        if self.writer is not None:
            self.writer.close()
        await asyncio.wait_for(self.server.wait_closed(), 5)

    async def send(self, cmd: str, payload: bytes = b""):
        self.writer.write(bp.encode_message(REGTEST.magic, cmd, payload))
        await self.writer.drain()

    async def _handle(self, reader, writer):
        self.writer = writer
        try:
            while True:
                header = await reader.readexactly(24)
                cmd, length, checksum = bp.decode_header(header, REGTEST.magic)
                payload = await reader.readexactly(length) if length else b""
                assert bp.sha256d(payload)[:4] == checksum
                if cmd == "version":
                    await self.send("version", bp.build_version(nonce=12345, start_height=7))
                    await self.send("verack")
                elif cmd == "verack":
                    self.ready.set()
                await self.received.put((cmd, payload))
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    async def expect(self, cmd: str, timeout: float = 5.0) -> bytes:
        end = asyncio.get_event_loop().time() + timeout
        while True:
            left = end - asyncio.get_event_loop().time()
            if left <= 0:
                raise asyncio.TimeoutError(f"no {cmd}")
            got, payload = await asyncio.wait_for(self.received.get(), left)
            if got == cmd:
                return payload


class TestPrimitives(unittest.TestCase):
    def test_varint_roundtrip_and_canonical(self):
        for n in (0, 1, 0xFC, 0xFD, 0xFFFF, 0x10000, 0xFFFFFFFF, 0x100000000):
            self.assertEqual(bp.Reader(bp.encode_varint(n)).varint(), n)
        with self.assertRaises(bp.ParseError):
            bp.Reader(b"\xfd\x01\x00").varint()          # ترميز غير قانوني

    def test_message_framing(self):
        msg = bp.encode_message(REGTEST.magic, "ping", b"12345678")
        cmd, length, checksum = bp.decode_header(msg[:24], REGTEST.magic)
        self.assertEqual((cmd, length), ("ping", 8))
        self.assertEqual(checksum, bp.sha256d(msg[24:])[:4])
        with self.assertRaises(bp.ParseError):
            bp.decode_header(msg[:24], bp.NETWORKS["mainnet"].magic)

    def test_version_roundtrip(self):
        info = bp.parse_version(bp.build_version(nonce=99, start_height=5))
        self.assertEqual((info["nonce"], info["start_height"], info["version"]), (99, 5, bp.PROTOCOL_VERSION))

    def test_real_genesis_block(self):
        blk = bp.parse_block(bytes.fromhex(GENESIS_HEX))
        self.assertEqual(blk.hash_hex(), GENESIS_HASH)
        self.assertEqual(blk.txs[0].txid_hex, GENESIS_TXID)
        testnet_like = bp.NETWORKS["testnet"]
        self.assertIsNone(bp.check_block(blk, testnet_like, now=1_800_000_000))

    def test_mainnet_difficulty_floor_rejects_cheap_blocks(self):
        blk = bp.parse_block(bytes.fromhex(GENESIS_HEX))
        self.assertEqual(bp.check_block(blk, bp.NETWORKS["mainnet"], now=1_800_000_000), "difficulty_below_floor")

    def test_tampered_blocks_rejected(self):
        raw = bytearray(bytes.fromhex(GENESIS_HEX))
        raw[76] ^= 0xFF                                    # nonce
        blk = bp.parse_block(bytes(raw))
        self.assertEqual(bp.check_block(blk, bp.NETWORKS["testnet"], now=1_800_000_000), "insufficient_pow")
        good = mine_regtest_block()
        target = bp.bits_to_target(REGTEST.pow_limit_bits)
        for nonce in range(1000):             # أعد التعدين بجذر Merkle خاطئ كي ينجح PoW ويفشل Merkle
            hdr = good[:36] + b"\x01" * 32 + good[68:76] + struct.pack("<I", nonce)
            if int.from_bytes(bp.sha256d(hdr), "little") <= target:
                break
        forged = bp.parse_block(hdr + good[80:])
        self.assertEqual(bp.check_block(forged, REGTEST), "bad_merkle_root")

    def test_regtest_block_valid(self):
        blk = bp.parse_block(mine_regtest_block())
        self.assertIsNone(bp.check_block(blk, REGTEST))

    def test_segwit_txid_excludes_witness(self):
        plain = bp.parse_tx(_tx_bytes(b"\x07" * 32, 0, 1000))
        seg = bp.parse_tx(_tx_bytes(b"\x07" * 32, 0, 1000, witness=True))
        self.assertTrue(seg.has_witness)
        self.assertEqual(seg.txid, plain.txid)
        self.assertNotEqual(seg.wtxid, seg.txid)
        self.assertEqual(bp._strip_witness(seg), plain.raw)

    def test_tx_structure_checks(self):
        tx = bp.parse_tx(_tx_bytes(b"\x07" * 32, 0, 1000))
        self.assertIsNone(bp.check_tx_structure(tx))
        self.assertEqual(bp.check_tx_structure(bp.parse_tx(_tx_bytes(b"\x07" * 32, 0, bp.MAX_MONEY + 1))),
                         "bad_output_value")
        self.assertEqual(bp.check_tx_structure(bp.parse_tx(_coinbase())), "unexpected_coinbase")
        with self.assertRaises(bp.ParseError):
            bp.parse_tx(tx.raw + b"\x00")

    def test_merkle_mutation_detected(self):
        a, b, c = (bytes([i]) * 32 for i in (1, 2, 3))
        _, m1 = bp.merkle_root_of([a, b, c])
        _, m2 = bp.merkle_root_of([a, b, c, c])
        self.assertFalse(m1)
        self.assertTrue(m2)
        r1, _ = bp.merkle_root_of([a, b, c])
        r2, _ = bp.merkle_root_of([a, b, c, c])
        self.assertEqual(r1, r2)                           # نفس الجذر، لذلك الكشف ضروري

    def test_txpool_bounds(self):
        pool = bp.TxPool(max_txs=2)
        txs = [bp.parse_tx(_tx_bytes(bytes([i]) * 32, 0, 1000)) for i in range(3)]
        for t in txs:
            pool.add(t)
        self.assertEqual(len(pool), 2)
        self.assertNotIn(txs[0].txid, pool)


class TestGatewayLoopback(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.peer = FakePeer()
        await self.peer.start()
        self.events = []
        self.gw = bp.BitcoinGateway("regtest", max_outbound=1, peers=[f"127.0.0.1:{self.peer.port}"],
                                    on_event=self._on_event)
        await self.gw.start()
        await asyncio.wait_for(self.peer.ready.wait(), 5)
        for _ in range(100):
            if self.gw.status()["peers_ready"]:
                break
            await asyncio.sleep(0.05)
        self.assertEqual(self.gw.status()["peers_ready"], 1)

    async def asyncTearDown(self):
        await self.gw.stop()
        await self.peer.stop()

    async def _on_event(self, kind, data):
        self.events.append((kind, data))

    async def _wait_event(self, kind):
        for _ in range(100):
            for k, d in self.events:
                if k == kind:
                    return d
            await asyncio.sleep(0.05)
        self.fail(f"no {kind} event")

    async def test_handshake_and_sendheaders(self):
        await self.peer.expect("version")
        await self.peer.expect("sendheaders")
        self.assertEqual(self.gw.status()["peers"][0]["start_height"], 7)

    async def test_ping_pong(self):
        await self.peer.send("ping", b"abcdefgh")
        self.assertEqual(await self.peer.expect("pong"), b"abcdefgh")

    async def test_receive_transaction_via_inv_getdata(self):
        raw = _tx_bytes(b"\x09" * 32, 1, 5000, witness=True)
        tx = bp.parse_tx(raw)
        await self.peer.send("inv", bp.build_inv([(bp.MSG_TX, tx.txid)]))
        gd = bp.parse_inv(await self.peer.expect("getdata"))
        self.assertEqual(gd, [(bp.MSG_WITNESS_TX, tx.txid)])
        await self.peer.send("tx", raw)
        ev = await self._wait_event("tx")
        self.assertEqual(ev["txid"], tx.txid_hex)
        self.assertEqual(ev["hex"], raw.hex())
        self.assertEqual(ev["verification"], "structure_only")
        self.assertIn(tx.txid, self.gw.pool)

    async def test_duplicate_inv_not_requested_twice(self):
        txid = bp.sha256d(b"dup")
        await self.peer.send("inv", bp.build_inv([(bp.MSG_TX, txid)]))
        await self.peer.expect("getdata")
        await self.peer.send("inv", bp.build_inv([(bp.MSG_TX, txid)]))
        await self.peer.send("ping", b"12345678")
        await self.peer.expect("pong")
        self.assertTrue(self.peer.received.empty() or all(c != "getdata" for c, _ in list(self.peer.received._queue)))

    async def test_receive_valid_block_and_reject_invalid(self):
        raw = mine_regtest_block()
        blk = bp.parse_block(raw)
        await self.peer.send("inv", bp.build_inv([(bp.MSG_BLOCK, blk.hash())]))
        gd = bp.parse_inv(await self.peer.expect("getdata"))
        self.assertEqual(gd, [(bp.MSG_WITNESS_BLOCK, blk.hash())])
        await self.peer.send("block", raw)
        ev = await self._wait_event("block")
        self.assertEqual(ev["hash"], blk.hash_hex())
        self.assertEqual(ev["verification"], "header_pow+merkle")
        bad = bytearray(raw)
        bad[-1] ^= 0xFF                                   # يفسد الـcoinbase → merkle لا يطابق
        await self.peer.send("block", bytes(bad))
        for _ in range(100):
            if self.gw.stats["block_rejected"]:
                break
            await asyncio.sleep(0.05)
        self.assertEqual(self.gw.stats["block_received"], 1)
        self.assertEqual(self.gw.stats["block_rejected"], 1)

    async def test_broadcast_tx_is_announced_and_served(self):
        raw = _tx_bytes(b"\x0a" * 32, 0, 777, witness=True)
        rep = await self.gw.broadcast_tx(raw.hex())
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["announced_to"], 1)
        inv = bp.parse_inv(await self.peer.expect("inv"))
        self.assertEqual(inv[0][0], bp.MSG_TX)
        await self.peer.send("getdata", bp.build_inv([(bp.MSG_WITNESS_TX, inv[0][1])]))
        self.assertEqual(await self.peer.expect("tx"), raw)
        await self.peer.send("getdata", bp.build_inv([(bp.MSG_TX, inv[0][1])]))
        self.assertEqual(await self.peer.expect("tx"), bp._strip_witness(bp.parse_tx(raw)))
        self.assertEqual(self.gw.status()["served_tx"][rep["txid"]], 1)

    async def test_broadcast_rejects_garbage(self):
        self.assertFalse((await self.gw.broadcast_tx("zz"))["ok"])
        self.assertFalse((await self.gw.broadcast_tx("00"))["ok"])
        self.assertFalse((await self.gw.broadcast_tx(_coinbase().hex()))["ok"])

    async def test_submit_block_announces_headers_and_serves_block(self):
        raw = mine_regtest_block()
        await self.peer.send("sendheaders")
        await self.peer.send("ping", b"12345678")
        await self.peer.expect("pong")
        rep = await self.gw.submit_block(raw.hex())
        self.assertTrue(rep["ok"], rep)
        hdrs = await self.peer.expect("headers")
        self.assertEqual(hdrs[1:81], raw[:80])
        await self.peer.send("getdata", bp.build_inv([(bp.MSG_WITNESS_BLOCK, bp.sha256d(raw[:80]))]))
        self.assertEqual(await self.peer.expect("block"), raw)

    async def test_submit_block_rejects_bad_pow(self):
        raw = bytearray(mine_regtest_block())
        for n in range(256):
            raw[76] = n
            if int.from_bytes(bp.sha256d(bytes(raw[:80])), "little") > bp.bits_to_target(REGTEST.pow_limit_bits):
                break
        rep = await self.gw.submit_block(bytes(raw).hex())
        self.assertFalse(rep["ok"])
        self.assertIn("insufficient_pow", rep["error"])

    async def test_malformed_frame_drops_peer(self):
        self.peer.writer.write(b"\x00" * 24)
        await self.peer.writer.drain()
        for _ in range(100):
            if self.gw.stats["protocol_errors"]:
                break
            await asyncio.sleep(0.05)
        self.assertEqual(self.gw.stats["protocol_errors"], 1)


class TestInboundAndConfig(unittest.IsolatedAsyncioTestCase):
    async def test_inbound_listener_handshake(self):
        gw = bp.BitcoinGateway("regtest", max_outbound=0, listen_host="127.0.0.1", listen_port=0)
        await gw.start()
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", gw.listen_port)
            writer.write(bp.encode_message(REGTEST.magic, "version", bp.build_version(nonce=4242)))
            await writer.drain()
            seen = set()
            for _ in range(3):
                header = await asyncio.wait_for(reader.readexactly(24), 5)
                cmd, length, _ = bp.decode_header(header, REGTEST.magic)
                if length:
                    await reader.readexactly(length)
                seen.add(cmd)
                if "version" in seen and "verack" in seen:
                    break
            self.assertTrue({"version", "verack"} <= seen)
            writer.close()
        finally:
            await gw.stop()

    def test_enabled_flag_defaults_off(self):
        self.assertFalse(bp.btc_p2p_enabled())
        self.assertTrue(bp.btc_p2p_enabled(env_value="1"))
        self.assertFalse(bp.btc_p2p_enabled(False, "1"))
        with self.assertRaises(ValueError):
            bp.get_network("nonet")


if __name__ == "__main__":
    unittest.main()


try:
    import aiohttp  # noqa: F401
except ImportError:      # بيئات CI الخفيفة
    aiohttp = None


@unittest.skipIf(aiohttp is None, "aiohttp غير مثبّت")
class TestLauncherEndpoints(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import collections
        import os
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer
        from ai import node_launcher as nl
        self.os, self.nl = os, nl
        self.gw = bp.BitcoinGateway("regtest", max_outbound=0)
        app = web.Application()
        app["btc_gateway"] = self.gw
        app["btc_recent"] = collections.deque(maxlen=20)
        app.add_routes([web.get("/s", nl.handle_btc_status), web.post("/tx", nl.handle_btc_broadcast_tx),
                        web.post("/blk", nl.handle_btc_submit_block)])
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self._old = os.environ.pop("NSM_BTC_API_TOKEN", None)

    async def asyncTearDown(self):
        await self.client.close()
        if self._old is not None:
            self.os.environ["NSM_BTC_API_TOKEN"] = self._old
        else:
            self.os.environ.pop("NSM_BTC_API_TOKEN", None)

    async def test_status_open_and_posts_require_token(self):
        r = await self.client.get("/s")
        self.assertEqual(r.status, 200)
        self.assertEqual((await r.json())["network"], "regtest")
        r = await self.client.post("/tx", json={"hex": "00"})
        self.assertEqual(r.status, 503)                      # لا توكن مضبوط → مرفوض
        self.os.environ["NSM_BTC_API_TOKEN"] = "secret-test-token"
        r = await self.client.post("/tx", json={"hex": "00"})
        self.assertEqual(r.status, 401)
        r = await self.client.post("/tx", json={"hex": "00"}, headers={"Authorization": "Bearer secret-test-token"})
        self.assertEqual(r.status, 400)                      # مصرَّح لكن المعاملة غير صالحة
        raw = _tx_bytes(b"\x0b" * 32, 0, 10).hex()
        r = await self.client.post("/tx", json={"hex": raw}, headers={"Authorization": "Bearer secret-test-token"})
        self.assertEqual(r.status, 200)
        self.assertTrue((await r.json())["ok"])
        r = await self.client.post("/blk", json={"hex": mine_regtest_block().hex()},
                                   headers={"Authorization": "Bearer secret-test-token"})
        self.assertEqual(r.status, 200)
