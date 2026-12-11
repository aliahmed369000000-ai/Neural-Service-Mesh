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


def mine_regtest_block(prev: bytes = b"\x00" * 32, extra_txs=(), ts: int = 1_700_000_000, height: int = 1) -> bytes:
    txs = [bp.parse_tx(_coinbase(height))] + [bp.parse_tx(t) for t in extra_txs]
    root, _ = bp.merkle_root_of([t.txid for t in txs])
    bits = REGTEST.pow_limit_bits
    target = bp.bits_to_target(bits)
    for nonce in range(1_000_000):
        hdr = struct.pack("<i32s32sIII", 1, prev, root, ts, bits, nonce)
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


# ===========================================================================
# سلسلة الترويسات
# ===========================================================================
import dataclasses


def mine_header(prev: bytes, bits: int, ts: int, *, merkle: bytes = b"\x22" * 32, start: int = 0) -> bytes:
    target = bp.bits_to_target(bits)
    for nonce in range(start, start + 5_000_000):
        hdr = struct.pack("<i32s32sIII", 1, prev, merkle, ts, bits, nonce)
        if int.from_bytes(bp.sha256d(hdr), "little") <= target:
            return hdr
    raise RuntimeError("no_nonce")


def _hash(hdr: bytes) -> bytes:
    return bp.sha256d(hdr)


def _custom_net(genesis_bits: int = 0x207FFFFF, **kw) -> bp.NetParams:
    gen = mine_header(b"\x00" * 32, genesis_bits, 1_700_000_000)
    return dataclasses.replace(REGTEST, genesis_header=gen, **kw)


NOW = 1_800_000_000.0


class TestHeaderChain(unittest.TestCase):
    def test_compact_roundtrip_and_known_vector(self):
        for b in (0x1D00FFFF, 0x1D00D86A, 0x1B0404CB, 0x207FFFFF, 0x1C3FFFC0):
            self.assertEqual(bp.target_to_bits(bp.bits_to_target(b)), b)
        # أقصى تخفيض للصعوبة عن الحدّ: target/4 → المتجه المعروف 0x1c3fffc0
        self.assertEqual(bp.target_to_bits(bp.bits_to_target(0x1D00FFFF) // 4), 0x1C3FFFC0)

    def test_real_genesis_hashes_for_all_networks(self):
        known = {"mainnet": GENESIS_HASH,
                 "testnet": "000000000933ea01ad0ee984209779baaec3ced90fa3f408719526f8d77f4943",
                 "regtest": "0f9188f13cb7b2c71f2a335e3a4fc328bf5beb436012afca590b1a11466e2206",
                 "signet": "00000008819873e925422c1ff0f99f7cc9bbb232af63a077a480a3633bee1ef6"}
        for name, want in known.items():
            self.assertEqual(_hash(bp.NETWORKS[name].genesis_header)[::-1].hex(), want, name)
            self.assertEqual(bp.HeaderChain(bp.NETWORKS[name]).height, 0)

    def test_extend_and_reject_rules(self):
        net = _custom_net()
        ch = bp.HeaderChain(net)
        prev, ts = _hash(net.genesis_header), 1_700_000_100
        for i in range(3):
            h = mine_header(prev, net.pow_limit_bits, ts + i * 10)
            self.assertEqual(ch.add_header(h, NOW), (None, "extended"))
            prev = _hash(h)
        self.assertEqual((ch.height, ch.tip_hash), (3, prev))
        self.assertEqual(ch.add_header(ch.header_at(3), NOW), (None, "known"))
        orphan = mine_header(b"\x77" * 32, net.pow_limit_bits, ts + 99)
        self.assertEqual(ch.add_header(orphan, NOW)[0], "unknown_parent")
        wrong_bits = mine_header(prev, 0x201FFFFF, ts + 99)
        self.assertEqual(ch.add_header(wrong_bits, NOW)[0], "bad_difficulty_bits")
        old = mine_header(prev, net.pow_limit_bits, 1_700_000_000)          # ≤ median-time-past
        self.assertEqual(ch.add_header(old, NOW)[0], "time_too_old")
        future = mine_header(prev, net.pow_limit_bits, int(NOW) + 3 * 3600)
        self.assertEqual(ch.add_header(future, NOW)[0], "time_too_far_in_future")
        bad_pow = bytearray(mine_header(prev, net.pow_limit_bits, ts + 50))
        for n in range(256):
            bad_pow[76] = n
            if int.from_bytes(_hash(bytes(bad_pow)), "little") > bp.bits_to_target(net.pow_limit_bits):
                break
        self.assertEqual(ch.add_header(bytes(bad_pow), NOW)[0], "insufficient_pow")
        self.assertEqual(ch.height, 3)                                       # لا شيء من المرفوض دخل

    def test_retarget_every_interval(self):
        net = _custom_net(no_retarget=False, retarget_interval=4)
        ch = bp.HeaderChain(net)
        prev, ts = _hash(net.genesis_header), 1_700_000_001
        for i in range(3):                                                   # ارتفاعات 1..3 بفاصل ثانية واحدة
            h = mine_header(prev, net.pow_limit_bits, ts + i)
            self.assertEqual(ch.add_header(h, NOW)[1], "extended")
            prev = _hash(h)
        # الارتفاع 4 = حدّ إعادة الضبط: الفترة الفعلية قصيرة جداً → تُقصّ إلى 1/4 فيصير الهدف أصغر بأربع مرات
        want = bp.target_to_bits(bp.bits_to_target(net.pow_limit_bits) * (4 * 600 // 4) // (4 * 600))
        self.assertEqual(want, bp.target_to_bits(bp.bits_to_target(net.pow_limit_bits) // 4))
        self.assertEqual(ch.add_header(mine_header(prev, net.pow_limit_bits, ts + 3), NOW)[0], "bad_difficulty_bits")
        good = mine_header(prev, want, ts + 3)
        self.assertEqual(ch.add_header(good, NOW), (None, "extended"))
        # أبطأ بكثير → يرجع الهدف إلى الحدّ الأقصى ولا يتجاوزه
        prev2 = _hash(good)
        for i in range(3):
            h = mine_header(prev2, want, ts + 100_000 * (i + 1))
            self.assertEqual(ch.add_header(h, NOW)[1], "extended")
            prev2 = _hash(h)
        # الارتفاع 8: الفترة تُقصّ إلى ×4 → الهدف ×4 مع فقد دقة compact (0x201fffff×4 = 0x207ffffc، لا 0x207fffff)
        slow_bits = bp.target_to_bits(bp.bits_to_target(want) * 4)
        self.assertEqual(slow_bits, 0x207FFFFC)
        self.assertEqual(ch.add_header(mine_header(prev2, net.pow_limit_bits, ts + 400_000), NOW)[0],
                         "bad_difficulty_bits")
        self.assertEqual(ch.add_header(mine_header(prev2, slow_bits, ts + 400_000), NOW), (None, "extended"))

    def test_retarget_never_exceeds_pow_limit(self):
        net = _custom_net(no_retarget=False, retarget_interval=4)
        ch = bp.HeaderChain(net)
        prev = _hash(net.genesis_header)
        for i in range(3):
            h = mine_header(prev, net.pow_limit_bits, 1_700_000_001 + 100_000 * i)
            ch.add_header(h, NOW)
            prev = _hash(h)
        self.assertEqual(ch.add_header(mine_header(prev, net.pow_limit_bits, 1_700_400_000), NOW),
                         (None, "extended"))

    def test_testnet_min_difficulty_rule_and_walkback(self):
        net = _custom_net(genesis_bits=0x201FFFFF, no_retarget=False, allow_min_diff=True)
        ch = bp.HeaderChain(net)
        g, t0 = _hash(net.genesis_header), 1_700_000_001
        b1 = mine_header(g, 0x201FFFFF, t0)                                  # فجوة صغيرة → صعوبة الأب
        self.assertEqual(ch.add_header(b1, NOW)[1], "extended")
        slow_wrong = mine_header(_hash(b1), 0x201FFFFF, t0 + 1300)           # تأخّر >20د → يجب حدّ الصعوبة الدنيا
        self.assertEqual(ch.add_header(slow_wrong, NOW)[0], "bad_difficulty_bits")
        b2 = mine_header(_hash(b1), net.pow_limit_bits, t0 + 1300)
        self.assertEqual(ch.add_header(b2, NOW)[1], "extended")
        # بعد كتلة صعوبة دنيا، الكتلة السريعة تعود لآخر صعوبة «حقيقية» (walk-back) لا لصعوبة الأب
        fast_wrong = mine_header(_hash(b2), net.pow_limit_bits, t0 + 1310)
        self.assertEqual(ch.add_header(fast_wrong, NOW)[0], "bad_difficulty_bits")
        fast_ok = mine_header(_hash(b2), 0x201FFFFF, t0 + 1310)
        self.assertEqual(ch.add_header(fast_ok, NOW)[1], "extended")

    def test_fork_and_reorg_by_chainwork(self):
        net = _custom_net()
        ch = bp.HeaderChain(net)
        g, bits = _hash(net.genesis_header), net.pow_limit_bits

        def build(prev, n, salt):
            out = []
            for i in range(n):
                h = mine_header(prev, bits, 1_700_000_100 + i * 10, merkle=bytes([salt]) * 32)
                out.append(h)
                prev = _hash(h)
            return out
        a, b = build(g, 3, 0xA1), build(g, 4, 0xB2)
        for h in a:
            self.assertEqual(ch.add_header(h, NOW)[1], "extended")
        statuses = [ch.add_header(h, NOW)[1] for h in b]
        self.assertEqual(statuses, ["fork", "fork", "fork", "reorg"])        # الرابع فقط يتفوق بالعمل
        self.assertEqual((ch.height, ch.tip_hash), (4, _hash(b[-1])))
        self.assertTrue(ch.is_main(_hash(b[0])))
        self.assertFalse(ch.is_main(_hash(a[0])))
        self.assertIn(_hash(a[0]), ch)                                       # الفرع القديم محفوظ
        a4 = mine_header(_hash(a[-1]), bits, 1_700_000_200, merkle=b"\xa1" * 32)
        self.assertEqual(ch.add_header(a4, NOW)[1], "fork")                  # تعادل في العمل: لا تبديل
        a5 = mine_header(_hash(a4), bits, 1_700_000_210, merkle=b"\xa1" * 32)
        self.assertEqual(ch.add_header(a5, NOW)[1], "reorg")

    def test_locator_and_headers_after(self):
        net = _custom_net()
        ch = bp.HeaderChain(net)
        prev, hdrs = _hash(net.genesis_header), []
        for i in range(30):
            h = mine_header(prev, net.pow_limit_bits, 1_700_000_100 + i * 10)
            ch.add_header(h, NOW)
            hdrs.append(h)
            prev = _hash(h)
        loc = ch.locator()
        self.assertEqual(loc[0], ch.tip_hash)
        self.assertEqual(loc[-1], _hash(net.genesis_header))
        self.assertLess(len(loc), 30)                                       # يتباعد أسّياً بعد 10
        self.assertEqual(ch.headers_after([_hash(hdrs[9])]), hdrs[10:])
        self.assertEqual(ch.headers_after([_hash(hdrs[9])], stop=_hash(hdrs[12])), hdrs[10:13])
        self.assertEqual(ch.headers_after([b"\x01" * 32])[0], hdrs[0])      # موضع مجهول → من بعد genesis
        self.assertEqual(ch.headers_after([_hash(hdrs[9])], limit=2), hdrs[10:12])


def _chain_blocks(n: int, start_prev: bytes = None, t0: int = 1_700_000_000):
    prev = start_prev if start_prev is not None else bp.sha256d(REGTEST.genesis_header)
    out = []
    for i in range(n):
        raw = mine_regtest_block(prev, ts=t0 + i * 10, height=i + 1)
        blk = bp.parse_block(raw)
        out.append((raw, blk))
        prev = blk.hash()
    return out


class TestGatewayHeaderSync(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.peer = FakePeer()
        await self.peer.start()
        self.events = []
        self.gw = bp.BitcoinGateway("regtest", max_outbound=1, peers=[f"127.0.0.1:{self.peer.port}"],
                                    on_event=self._on_event, track_headers=True)
        await self.gw.start()
        await asyncio.wait_for(self.peer.ready.wait(), 5)
        await self.peer.expect("getheaders")          # الطلب الأول بعد المصافحة (start_height=7 > 0)

    async def asyncTearDown(self):
        await self.gw.stop()
        await self.peer.stop()

    async def _on_event(self, kind, data):
        self.events.append((kind, data))

    async def _wait(self, cond, what):
        for _ in range(100):
            if cond():
                return
            await asyncio.sleep(0.05)
        self.fail(what)

    def _event(self, kind):
        return next((d for k, d in self.events if k == kind), None)

    def _headers_msg(self, hdrs):
        return bp.encode_varint(len(hdrs)) + b"".join(h + b"\x00" for h in hdrs)

    async def test_locator_in_first_getheaders_is_genesis(self):
        gw2 = bp.BitcoinGateway("regtest", track_headers=True)
        self.assertEqual(gw2.chain.locator(), [bp.sha256d(REGTEST.genesis_header)])

    async def test_headers_extend_chain_emit_tip_and_request_blocks(self):
        blocks = _chain_blocks(3)
        await self.peer.send("headers", self._headers_msg([b.header for _, b in blocks]))
        await self._wait(lambda: self._event("tip"), "no tip event")
        tip = self._event("tip")
        self.assertEqual((tip["height"], tip["hash"]), (3, blocks[-1][1].hash_hex()))
        self.assertEqual(self.gw.chain.height, 3)
        gd = bp.parse_inv(await self.peer.expect("getdata"))
        self.assertEqual(gd, [(bp.MSG_WITNESS_BLOCK, b.hash()) for _, b in blocks])
        st = self.gw.status()
        self.assertEqual(st["header_chain"]["height"], 3)
        self.assertEqual(st["stats"]["headers_received"], 3)
        # الإصدار التالي من version يعلن ارتفاع سلسلتنا لا الصفر
        self.assertEqual(self.gw.current_height(), 3)

    async def test_orphan_block_is_refetched_once_its_header_arrives(self):
        blocks = _chain_blocks(2)
        await self.peer.send("inv", bp.build_inv([(bp.MSG_BLOCK, blocks[1][1].hash())]))   # إعلان ⇒ نطلبها ونعلّمها «مرئية»
        await self.peer.expect("getdata")
        await self.peer.send("block", blocks[1][0])                      # الكتلة 2 قبل معرفة الكتلة 1
        await self._wait(lambda: self.gw.stats["block_orphans"] == 1, "orphan not counted")
        await self.peer.expect("getheaders")
        self.assertEqual(self.gw.stats["block_received"], 0)
        await self.peer.send("headers", self._headers_msg([b.header for _, b in blocks]))
        gd = bp.parse_inv(await self.peer.expect("getdata"))
        self.assertEqual(gd, [(bp.MSG_WITNESS_BLOCK, b.hash()) for _, b in blocks])   # الكتلة اليتيمة تُطلب ثانية
        await self.peer.send("block", blocks[0][0])
        await self.peer.send("block", blocks[1][0])
        await self._wait(lambda: self.gw.stats["block_received"] == 2, "blocks not received after refetch")

    async def test_block_connected_to_known_header_reports_height(self):
        blocks = _chain_blocks(2)
        await self.peer.send("headers", self._headers_msg([b.header for _, b in blocks]))
        await self._wait(lambda: self.gw.chain.height == 2, "headers not applied")
        await self.peer.send("block", blocks[0][0])
        await self._wait(lambda: self._event("block"), "no block event")
        ev = self._event("block")
        self.assertEqual((ev["height"], ev["on_best_chain"]), (1, True))
        self.assertEqual(ev["verification"], "header_chain+pow+merkle")

    async def test_orphan_block_is_not_accepted_and_requests_headers(self):
        raw = mine_regtest_block(b"\x66" * 32, ts=1_700_000_500, height=9)
        await self.peer.send("block", raw)
        await self.peer.expect("getheaders")
        self.assertEqual(self.gw.stats["block_orphans"], 1)
        self.assertEqual(self.gw.stats["block_received"], 0)
        self.assertIsNone(self._event("block"))
        self.assertEqual(self.gw.status()["peers_ready"], 1)                # ليست مخالفة: القرين باقٍ

    async def test_header_with_wrong_difficulty_bans_peer(self):
        prev = bp.sha256d(REGTEST.genesis_header)
        bad = mine_header(prev, 0x201FFFFF, 1_700_000_100)                  # regtest: الصعوبة ثابتة = 0x207fffff
        await self.peer.send("headers", self._headers_msg([bad]))
        await self._wait(lambda: self.gw.stats["headers_rejected"] == 1, "not rejected")
        await self._wait(lambda: self.gw.status()["peers_ready"] == 0, "peer not dropped")
        self.assertEqual(self.gw.chain.height, 0)

    async def test_unknown_parent_headers_ask_for_more_without_ban(self):
        far = mine_header(b"\x55" * 32, REGTEST.pow_limit_bits, 1_700_000_100)
        await self.peer.send("headers", self._headers_msg([far]))
        await self.peer.expect("getheaders")
        self.assertEqual(self.gw.stats["headers_orphan"], 1)
        self.assertEqual(self.gw.status()["peers_ready"], 1)

    async def test_full_batch_triggers_follow_up_getheaders(self):
        # دفعة من 2000 ترويسة صحيحة تعني أن هناك المزيد؛ نختبر المنطق بدفعة أصغر عبر الحدّ المحاكى
        old = bp.MAX_HEADERS
        bp.MAX_HEADERS = 3
        try:
            blocks = _chain_blocks(3)
            await self.peer.send("headers", self._headers_msg([b.header for _, b in blocks]))
            await self.peer.expect("getheaders")
            self.assertEqual(self.gw.chain.height, 3)
            self.assertIsNone(self._event("tip"))                           # أثناء المزامنة الكثيفة لا نغرق بأحداث
        finally:
            bp.MAX_HEADERS = old

    async def test_serves_getheaders_from_our_chain(self):
        blocks = _chain_blocks(3)
        await self.peer.send("headers", self._headers_msg([b.header for _, b in blocks]))
        await self._wait(lambda: self.gw.chain.height == 3, "headers not applied")
        locator = bp.sha256d(REGTEST.genesis_header)
        await self.peer.send("getheaders", struct.pack("<I", bp.PROTOCOL_VERSION) + bp.encode_varint(1)
                             + locator + b"\x00" * 32)
        payload = await self.peer.expect("headers")
        r = bp.Reader(payload)
        got = []
        for _ in range(r.count(2000)):
            got.append(r.read(80))
            r.varint()
        self.assertEqual(got, [b.header for _, b in blocks])
        self.assertEqual(self.gw.stats["headers_served"], 3)

    async def test_submit_block_requires_known_parent_and_valid_chain_rules(self):
        orphan = mine_regtest_block(b"\x44" * 32, ts=1_700_000_100, height=5)
        rep = await self.gw.submit_block(orphan.hex())
        self.assertFalse(rep["ok"])
        self.assertIn("unknown_parent", rep["error"])
        (raw, blk), = _chain_blocks(1)
        rep = await self.gw.submit_block(raw.hex())
        self.assertTrue(rep["ok"], rep)
        self.assertEqual((rep["chain_height"], rep["chain_status"]), (1, "extended"))
        self.assertEqual(self.gw.chain.tip_hash, blk.hash())


class TestHeaderTrackingConfig(unittest.TestCase):
    def test_chain_is_opt_in(self):
        self.assertIsNone(bp.BitcoinGateway("regtest").chain)
        self.assertIsNotNone(bp.BitcoinGateway("regtest", track_headers=True).chain)
        st = bp.BitcoinGateway("regtest").status()
        self.assertIsNone(st["header_chain"])
        self.assertIn("structure+pow_only", st["verification_level"])

    def test_env_flag(self):
        import os
        os.environ["NSM_BTC_HEADERS"] = "1"
        try:
            self.assertIsNotNone(bp.gateway_from_env().chain)
        finally:
            del os.environ["NSM_BTC_HEADERS"]
        self.assertIsNone(bp.gateway_from_env().chain)


class TestHeaderPersistence(unittest.IsolatedAsyncioTestCase):
    def _grow(self, ch, n, t0=1_700_000_100):
        prev = ch.tip_hash
        for i in range(n):
            h = mine_header(prev, ch.net.pow_limit_bits, t0 + i * 10)
            self.assertEqual(ch.add_header(h, NOW), (None, "extended"))
            prev = _hash(h)

    def test_roundtrip(self):
        import os, tempfile
        net = _custom_net()
        ch = bp.HeaderChain(net)
        self._grow(ch, 5)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "sub", "h.bin")
            self.assertEqual(ch.save(p), 5)
            ch2 = bp.HeaderChain(net)
            self.assertEqual(ch2.load(p, NOW), 5)
            self.assertEqual((ch2.height, ch2.tip_hash, ch2.chainwork), (ch.height, ch.tip_hash, ch.chainwork))
            self.assertEqual([f for f in os.listdir(os.path.dirname(p))], ["h.bin"])   # لا ملفات مؤقتة

    def test_load_revalidates_and_rejects_bad_files(self):
        import os, tempfile
        net = _custom_net()
        ch = bp.HeaderChain(net)
        self._grow(ch, 4)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "h.bin")
            ch.save(p)
            raw = bytearray(open(p, "rb").read())
            body = len(raw) - 4 * 80
            raw[body + 80 + 40] ^= 0xFF                      # إفساد ترويسة الارتفاع 2 (merkle) ⇒ PoW/ربط يفشل
            bad = os.path.join(d, "bad.bin")
            open(bad, "wb").write(raw)
            self.assertEqual(bp.HeaderChain(net).load(bad, NOW), 1)   # البادئة الصالحة فقط
            self.assertEqual(bp.HeaderChain(net).load(os.path.join(d, "none.bin"), NOW), 0)
            junk = os.path.join(d, "junk.bin")
            open(junk, "wb").write(b"garbage" * 100)
            self.assertEqual(bp.HeaderChain(net).load(junk, NOW), 0)
            other = dataclasses.replace(net, name="othernet")
            self.assertEqual(bp.HeaderChain(other).load(p, NOW), 0)    # شبكة مختلفة

    async def test_gateway_persists_on_stop_and_reloads(self):
        import os, tempfile
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "h.bin")
            gw = bp.BitcoinGateway("regtest", max_outbound=0, track_headers=True, headers_file=p)
            await gw.start()
            self.assertEqual(gw.headers_loaded, 0)
            prev, ts = gw.chain.tip_hash, 1_296_688_700
            for i in range(3):
                h = mine_header(prev, gw.chain.net.pow_limit_bits, ts + i * 10)
                self.assertEqual(gw.chain.add_header(h)[1], "extended")
                prev = _hash(h)
            await gw.stop()
            self.assertTrue(os.path.exists(p))
            gw2 = bp.BitcoinGateway("regtest", max_outbound=0, track_headers=True, headers_file=p)
            await gw2.start()
            try:
                self.assertEqual((gw2.headers_loaded, gw2.chain.height, gw2.chain.tip_hash), (3, 3, prev))
                hc = gw2.status()["header_chain"]
                self.assertEqual((hc["loaded_from_disk"], hc["persisted_height"]), (3, 3))
            finally:
                await gw2.stop()

    def test_env_headers_file(self):
        import os
        os.environ["NSM_BTC_HEADERS"], os.environ["NSM_BTC_HEADERS_FILE"] = "1", "/tmp/x_nsm_h.bin"
        try:
            self.assertEqual(bp.gateway_from_env().headers_file, "/tmp/x_nsm_h.bin")
        finally:
            del os.environ["NSM_BTC_HEADERS"], os.environ["NSM_BTC_HEADERS_FILE"]


class TestIncrementalHeaderSave(unittest.IsolatedAsyncioTestCase):
    def _grow(self, ch, n, t0=1_700_000_100, merkle=b"\x22" * 32, prev=None):
        prev = prev or ch.tip_hash
        for i in range(n):
            h = mine_header(prev, ch.net.pow_limit_bits, t0 + i * 10, merkle=merkle)
            self.assertIn(ch.add_header(h, NOW)[0], (None,))
            prev = _hash(h)

    def _inc(self, ch, path, saved):
        plan = ch.prepare_increment(saved)
        return saved if plan is None else ch.write_increment(path, plan)

    def test_append_matches_full_save_and_noop_when_unchanged(self):
        import os, tempfile
        net = _custom_net()
        ch = bp.HeaderChain(net)
        self._grow(ch, 3)
        with tempfile.TemporaryDirectory() as d:
            p, full = os.path.join(d, "h.bin"), os.path.join(d, "full.bin")
            saved = ch.save(p)
            self.assertIsNone(ch.prepare_increment(saved))                # لا جديد
            self._grow(ch, 4, t0=1_700_001_000)
            saved = self._inc(ch, p, saved)
            self.assertEqual(saved, 7)
            ch.save(full)
            self.assertEqual(open(p, "rb").read(), open(full, "rb").read())
            self.assertEqual(bp.HeaderChain(net).load(p, NOW), 7)

    def test_reorg_below_saved_height_truncates_then_appends(self):
        import os, tempfile
        net = _custom_net()
        ch = bp.HeaderChain(net)
        self._grow(ch, 5)
        with tempfile.TemporaryDirectory() as d:
            p, full = os.path.join(d, "h.bin"), os.path.join(d, "full.bin")
            saved = ch.save(p)                                           # 5
            fork_prev = _hash(ch.header_at(2))
            self._grow(ch, 5, t0=1_700_002_000, merkle=b"\x33" * 32, prev=fork_prev)   # فرع أطول من الارتفاع 2
            self.assertEqual((ch.height, ch.stats["reorgs"]), (7, 1))
            saved = self._inc(ch, p, saved)
            self.assertEqual(saved, 7)
            ch.save(full)
            self.assertEqual(open(p, "rb").read(), open(full, "rb").read())
            ch2 = bp.HeaderChain(net)
            self.assertEqual((ch2.load(p, NOW), ch2.tip_hash), (7, ch.tip_hash))

    def test_missing_or_mismatched_file_raises_for_full_fallback(self):
        import os, tempfile
        net = _custom_net()
        ch = bp.HeaderChain(net)
        self._grow(ch, 2)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "h.bin")
            ch.save(p)
            self._grow(ch, 2, t0=1_700_001_000)
            with self.assertRaises(OSError):
                ch.write_increment(os.path.join(d, "none.bin"), ch.prepare_increment(2))
            open(p, "wb").write(b"junk")
            ch._dirty_from = None
            with self.assertRaises(OSError):
                ch.write_increment(p, (3, b"x" * 160, 4))

    async def test_gateway_appends_without_rewriting_and_falls_back(self):
        import os, tempfile
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "h.bin")
            gw = bp.BitcoinGateway("regtest", max_outbound=0, track_headers=True, headers_file=p)
            await gw.start()
            try:
                prev, ts = gw.chain.tip_hash, 1_296_688_700
                for i in range(2):
                    h = mine_header(prev, gw.chain.net.pow_limit_bits, ts + i * 10)
                    gw.chain.add_header(h); prev = _hash(h)
                await gw._persist_headers()
                ino1 = os.stat(p).st_ino
                for i in range(2, 4):
                    h = mine_header(prev, gw.chain.net.pow_limit_bits, ts + i * 10)
                    gw.chain.add_header(h); prev = _hash(h)
                await gw._persist_headers()
                self.assertEqual(os.stat(p).st_ino, ino1)                 # إلحاق في نفس الملف لا استبدال
                self.assertEqual(gw._saved_height, 4)
                os.remove(p)                                              # ملف مفقود ⇒ حفظ كامل
                h = mine_header(prev, gw.chain.net.pow_limit_bits, ts + 99)
                gw.chain.add_header(h)
                await gw._persist_headers()
                self.assertEqual((gw._saved_height, bp.HeaderChain(gw.chain.net).load(p)), (5, 5))
            finally:
                await gw.stop()


def _slow_expected_min_diff(ch, parent_hash, parent_height, new_time):
    """مرجع بطيء (الخوارزمية الأصلية بالمشي على الأسلاف) لمقارنته بمسار O(1)."""
    net = ch.net
    anc = ch._ancestors(parent_hash, min(net.retarget_interval, parent_height + 1))
    parent = anc[0]
    if new_time > bp._hdr_time(parent) + 2 * bp.POW_SPACING:
        return net.pow_limit_bits
    i = 0
    while ((parent_height - i) % net.retarget_interval != 0 and bp._hdr_bits(anc[i]) == net.pow_limit_bits
           and i + 1 < len(anc)):
        i += 1
    return bp._hdr_bits(anc[i])


class TestMinDiffFastPath(unittest.TestCase):
    NET_KW = dict(no_retarget=False, allow_min_diff=True, retarget_interval=8)

    def _net(self):
        return _custom_net(**self.NET_KW)

    def test_fast_path_matches_reference_on_random_chain_and_reorg(self):
        import random
        rnd = random.Random(7)
        net = self._net()
        ch = bp.HeaderChain(net)
        ts = 1_700_000_100
        prev = ch.tip_hash
        seen_min, seen_walk = 0, 0
        for i in range(70):
            ts += rnd.choice([10, 60, 600, 600, 1300, 1500])          # بعضها > 20 دقيقة ⇒ صعوبة دنيا
            parent_h = ch.height_of(prev)
            want = _slow_expected_min_diff(ch, prev, parent_h, ts) if (parent_h + 1) % 8 else None
            if want is None:
                want = ch._expected_bits(prev, parent_h, ts, ch._ancestors(prev, bp.MEDIAN_TIME_SPAN))
            self.assertEqual(ch._expected_bits(prev, parent_h, ts, ch._ancestors(prev, bp.MEDIAN_TIME_SPAN)), want)
            seen_min += want == net.pow_limit_bits
            seen_walk += (parent_h + 1) % 8 != 0 and want != net.pow_limit_bits
            h = mine_header(prev, want, ts)
            self.assertEqual(ch.add_header(h, NOW)[0], None)
            prev = _hash(h)
        self.assertGreater(seen_min, 5)
        self.assertEqual(len(ch._wb), ch.height + 1)
        # فرع أطول من منتصف السلسلة ⇒ إعادة تنظيم؛ _wb يبقى متسقاً مع الخوارزمية المرجعية
        fork_prev, fts = _hash(ch.header_at(30)), int(bp._hdr_time(ch.header_at(30)))
        for i in range(60):
            fts += rnd.choice([10, 600, 1300])
            ph = ch.height_of(fork_prev)
            if (ph + 1) % 8:
                want = _slow_expected_min_diff(ch, fork_prev, ph, fts)
            else:
                want = ch._expected_bits(fork_prev, ph, fts, ch._ancestors(fork_prev, bp.MEDIAN_TIME_SPAN))
            h = mine_header(fork_prev, want, fts, merkle=b"\x44" * 32)
            self.assertIsNone(ch.add_header(h, NOW)[0])
            fork_prev = _hash(h)
        self.assertGreaterEqual(ch.stats["reorgs"], 1)
        self.assertEqual(len(ch._wb), ch.height + 1)
        for hh in range(1, ch.height + 1):                            # _wb مطابق لإعادة الحساب من الصفر
            exp = bp.HeaderChain._wb_value(ch, hh, bp._hdr_bits(ch.header_at(hh)), ch._wb[hh - 1])
            self.assertEqual(ch._wb[hh], exp)

    def test_long_min_diff_run_is_fast(self):
        net = self._net()
        net = dataclasses.replace(net, retarget_interval=2016)
        ch = bp.HeaderChain(net)
        ts, prev = 1_700_000_100, ch.tip_hash
        import time as _t
        t0 = _t.time()
        for i in range(1500):                                         # 1500 كتلة بصعوبة دنيا متتالية (قبل حدّ 2016)
            ts += 1300
            h = mine_header(prev, net.pow_limit_bits, ts)
            self.assertIsNone(ch.add_header(h, NOW + 10_000_000)[0])
            prev = _hash(h)
        self.assertLess(_t.time() - t0, 3.0)
