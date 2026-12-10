# -*- coding: utf-8 -*-
"""
ai/btc_p2p.py — بوابة اتصال حقيقية بشبكة Bitcoin P2P (استقبال معاملات، استقبال كتل، بث معاملة/كتلة)
====================================================================================================
تتحدث مع عقد Bitcoin الحقيقية بالبروتوكول السلكي الأصلي (version/verack، inv/getdata، tx، block، ping/pong).
بلا اعتماديات خارجية (asyncio + hashlib فقط).

ما تفعله:
  • اتصال صادر بعدة أقران (اكتشاف عبر DNS seeds أو قائمة صريحة) + استماع وارد اختياري.
  • استقبال المعاملات المُعلَن عنها (inv → getdata → tx): تحليل كامل للصيغة (بما فيها SegWit)،
    حساب txid/wtxid، فحوص بنيوية، وتخزين في mempool خفيف محدود الحجم.
  • استقبال الكتل: فحص الترويسة (PoW + هدف ≤ حدّ الشبكة + حدّ أدنى للصعوبة) وجذر Merkle (مع كشف CVE-2012-2459)
    وبنية الـcoinbase.
  • بث معاملة خام (broadcast_tx) وبث كتلة خام (submit_block) بعد التحقق المحلي؛ تُعلَن بـ inv وتُخدَّم عند getdata.

ما لا تفعله (صراحةً):
  • ليست عقدة تحقق كاملة: لا تنفّذ Script ولا تتحقق من UTXO ولا من إعادة ضبط الصعوبة ولا من سلسلة الترويسات.
    لذلك «verified» هنا تعني فحوص بنيوية + PoW فقط، وتُوسَم النتائج بذلك. لا تُعِد بثّ ما تستقبله إلى أقران آخرين.
  • الكتلة التي تُبثّ على mainnet يجب أن تحمل PoW حقيقياً بصعوبة الشبكة الفعلية؛ لا تقبلها الشبكة غير ذلك،
    ولا تُحاول هذه الوحدة أي تعدين (تعدين NSM الداخلي في ai/pow_chain.py سلسلة خاصة منفصلة).
  • لا مفاتيح ولا محفظة ولا توقيع.
الافتراضي في node_launcher: معطّلة؛ تُفعَّل صراحةً بـ --btc-p2p أو NSM_BTC_P2P=1.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import random
import struct
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("BtcP2P")

PROTOCOL_VERSION = 70016
USER_AGENT = b"/NSM-Gateway:0.1/"
NODE_WITNESS = 1 << 3
MAX_MESSAGE_PAYLOAD = 4_000_000 + 1_000     # حدّ بروتوكول Core للرسالة
MAX_INV_ITEMS = 50_000
MAX_ADDR_ITEMS = 1_000
MAX_HEADERS = 2_000
MAX_TX_SIZE = 400_000                        # حدّ سياسة standardness التقريبي (وزن 400k)
MAX_BLOCK_SIZE = 4_000_000
MAX_MONEY = 21_000_000 * 100_000_000
MAX_FUTURE_BLOCK_TIME = 2 * 60 * 60
HANDSHAKE_TIMEOUT = 15.0
PING_INTERVAL = 60.0
IDLE_TIMEOUT = 20 * 60.0

MSG_TX = 1
MSG_BLOCK = 2
MSG_WITNESS_FLAG = 1 << 30
MSG_WITNESS_TX = MSG_TX | MSG_WITNESS_FLAG
MSG_WITNESS_BLOCK = MSG_BLOCK | MSG_WITNESS_FLAG


# ---------------------------------------------------------------------------
# الشبكات
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NetParams:
    name: str
    magic: bytes
    port: int
    seeds: Tuple[str, ...]
    pow_limit_bits: int
    min_difficulty: float     # حدّ أدنى لصعوبة الكتل المقبولة (يمنع كتلاً رخيصة مزيّفة على mainnet)


NETWORKS: Dict[str, NetParams] = {
    "mainnet": NetParams(
        "mainnet", bytes.fromhex("f9beb4d9"), 8333,
        ("seed.bitcoin.sipa.be", "dnsseed.bluematt.me", "seed.bitcoin.jonasschnelli.ch",
         "seed.btc.petertodd.net", "seed.bitcoin.sprovoost.nl", "dnsseed.emzy.de", "seed.bitcoin.wiz.biz"),
        0x1D00FFFF, 1e12),
    "testnet": NetParams(
        "testnet", bytes.fromhex("0b110907"), 18333,
        ("testnet-seed.bitcoin.jonasschnelli.ch", "seed.tbtc.petertodd.net", "testnet-seed.bluematt.me"),
        0x1D00FFFF, 0.0),
    "signet": NetParams(
        "signet", bytes.fromhex("0a03cf40"), 38333,
        ("seed.signet.bitcoin.sprovoost.nl",), 0x1E0377AE, 0.0),
    "regtest": NetParams(
        "regtest", bytes.fromhex("fabfb5da"), 18444, (), 0x207FFFFF, 0.0),
}


def get_network(name: str) -> NetParams:
    try:
        return NETWORKS[name.strip().lower()]
    except (KeyError, AttributeError):
        raise ValueError(f"unknown_network:{name}") from None


# ---------------------------------------------------------------------------
# ترميز أساسي
# ---------------------------------------------------------------------------
def sha256d(data: bytes) -> bytes:
    return hashlib.sha256(hashlib.sha256(data).digest()).digest()


def encode_varint(n: int) -> bytes:
    if n < 0:
        raise ValueError("negative_varint")
    if n < 0xFD:
        return bytes([n])
    if n <= 0xFFFF:
        return b"\xfd" + struct.pack("<H", n)
    if n <= 0xFFFFFFFF:
        return b"\xfe" + struct.pack("<I", n)
    return b"\xff" + struct.pack("<Q", n)


class ParseError(ValueError):
    pass


class Reader:
    __slots__ = ("buf", "pos")

    def __init__(self, buf: bytes, pos: int = 0):
        self.buf = buf
        self.pos = pos

    def read(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.buf):
            raise ParseError("truncated")
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def u8(self) -> int:
        return self.read(1)[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def i64(self) -> int:
        return struct.unpack("<q", self.read(8))[0]

    def varint(self) -> int:
        first = self.u8()
        if first < 0xFD:
            return first
        if first == 0xFD:
            v, floor = struct.unpack("<H", self.read(2))[0], 0xFD
        elif first == 0xFE:
            v, floor = struct.unpack("<I", self.read(4))[0], 0x10000
        else:
            v, floor = struct.unpack("<Q", self.read(8))[0], 0x100000000
        if v < floor:
            raise ParseError("non_canonical_varint")
        return v

    def count(self, limit: int) -> int:
        n = self.varint()
        if n > limit:
            raise ParseError("count_too_large")
        return n

    def remaining(self) -> int:
        return len(self.buf) - self.pos


# ---------------------------------------------------------------------------
# إطار الرسائل
# ---------------------------------------------------------------------------
def encode_message(magic: bytes, command: str, payload: bytes = b"") -> bytes:
    cmd = command.encode("ascii")
    if len(cmd) > 12:
        raise ValueError("command_too_long")
    return magic + cmd.ljust(12, b"\x00") + struct.pack("<I", len(payload)) + sha256d(payload)[:4] + payload


def decode_header(header: bytes, magic: bytes) -> Tuple[str, int, bytes]:
    if len(header) != 24:
        raise ParseError("short_header")
    if header[:4] != magic:
        raise ParseError("bad_magic")
    raw_cmd = header[4:16]
    stripped = raw_cmd.rstrip(b"\x00")
    if b"\x00" in stripped or not all(32 < c < 127 for c in stripped) or not stripped:
        raise ParseError("bad_command")
    length = struct.unpack("<I", header[16:20])[0]
    if length > MAX_MESSAGE_PAYLOAD:
        raise ParseError("payload_too_large")
    return stripped.decode("ascii"), length, header[20:24]


def _net_addr(ip: str = "0.0.0.0", port: int = 0, services: int = 0, with_time: bool = False) -> bytes:
    try:
        parts = [int(x) for x in ip.split(".")]
        if len(parts) != 4 or any(not 0 <= x <= 255 for x in parts):
            raise ValueError
        packed = b"\x00" * 10 + b"\xff\xff" + bytes(parts)
    except ValueError:
        packed = b"\x00" * 16
    out = struct.pack("<Q", services) + packed + struct.pack(">H", port)
    return (struct.pack("<I", int(time.time())) + out) if with_time else out


def build_version(*, nonce: int, start_height: int = 0, services: int = NODE_WITNESS,
                  peer_ip: str = "0.0.0.0", peer_port: int = 0, relay: bool = True,
                  now: Optional[int] = None) -> bytes:
    return (struct.pack("<iQq", PROTOCOL_VERSION, services, int(now if now is not None else time.time()))
            + _net_addr(peer_ip, peer_port) + _net_addr()
            + struct.pack("<Q", nonce) + encode_varint(len(USER_AGENT)) + USER_AGENT
            + struct.pack("<i", start_height) + (b"\x01" if relay else b"\x00"))


def parse_version(payload: bytes) -> Dict[str, Any]:
    r = Reader(payload)
    version = struct.unpack("<i", r.read(4))[0]
    services = struct.unpack("<Q", r.read(8))[0]
    timestamp = r.i64()
    r.read(26)
    r.read(26)
    nonce = struct.unpack("<Q", r.read(8))[0]
    ua_len = r.count(256)
    user_agent = r.read(ua_len).decode("utf-8", "replace")
    start_height = struct.unpack("<i", r.read(4))[0]
    relay = bool(r.u8()) if r.remaining() else True
    return {"version": version, "services": services, "timestamp": timestamp, "nonce": nonce,
            "user_agent": user_agent, "start_height": start_height, "relay": relay}


def build_inv(items: List[Tuple[int, bytes]]) -> bytes:
    return encode_varint(len(items)) + b"".join(struct.pack("<I", t) + h for t, h in items)


def parse_inv(payload: bytes) -> List[Tuple[int, bytes]]:
    r = Reader(payload)
    n = r.count(MAX_INV_ITEMS)
    out = [(r.u32(), r.read(32)) for _ in range(n)]
    if r.remaining():
        raise ParseError("trailing_bytes")
    return out


# ---------------------------------------------------------------------------
# المعاملات
# ---------------------------------------------------------------------------
@dataclass
class TxIn:
    prev_txid: bytes
    prev_index: int
    script_sig: bytes
    sequence: int
    witness: List[bytes] = field(default_factory=list)


@dataclass
class TxOut:
    value: int
    script_pubkey: bytes


@dataclass
class Tx:
    version: int
    vin: List[TxIn]
    vout: List[TxOut]
    locktime: int
    raw: bytes
    txid: bytes
    wtxid: bytes
    has_witness: bool

    @property
    def txid_hex(self) -> str:
        return self.txid[::-1].hex()

    @property
    def wtxid_hex(self) -> str:
        return self.wtxid[::-1].hex()

    def is_coinbase(self) -> bool:
        return len(self.vin) == 1 and self.vin[0].prev_txid == b"\x00" * 32 and self.vin[0].prev_index == 0xFFFFFFFF

    def total_out(self) -> int:
        return sum(o.value for o in self.vout)

    def summary(self) -> Dict[str, Any]:
        return {"txid": self.txid_hex, "wtxid": self.wtxid_hex, "size": len(self.raw),
                "inputs": len(self.vin), "outputs": len(self.vout),
                "total_out_sats": self.total_out(), "segwit": self.has_witness}


def parse_tx_from(r: Reader) -> Tx:
    start = r.pos
    version = struct.unpack("<i", r.read(4))[0]
    has_witness = False
    if r.pos + 2 <= len(r.buf) and r.buf[r.pos] == 0x00 and r.buf[r.pos + 1] != 0x00:
        if r.buf[r.pos + 1] != 0x01:
            raise ParseError("bad_segwit_flag")
        r.pos += 2
        has_witness = True
    body_start = r.pos
    n_in = r.count(100_000)
    if n_in == 0:
        raise ParseError("no_inputs")
    vin: List[TxIn] = []
    for _ in range(n_in):
        prev = r.read(32)
        idx = r.u32()
        sl = r.count(MAX_TX_SIZE)
        script = r.read(sl)
        vin.append(TxIn(prev, idx, script, r.u32()))
    n_out = r.count(100_000)
    if n_out == 0:
        raise ParseError("no_outputs")
    vout: List[TxOut] = []
    for _ in range(n_out):
        value = r.i64()
        sl = r.count(MAX_TX_SIZE)
        vout.append(TxOut(value, r.read(sl)))
    body_end = r.pos
    if has_witness:
        any_wit = False
        for tin in vin:
            n_items = r.count(MAX_TX_SIZE)
            for _ in range(n_items):
                tin.witness.append(r.read(r.count(MAX_TX_SIZE)))
            any_wit = any_wit or n_items > 0
        if not any_wit:
            raise ParseError("superfluous_witness")
    locktime = r.u32()
    end = r.pos
    raw = r.buf[start:end]
    stripped = r.buf[start:start + 4] + r.buf[body_start:body_end] + r.buf[end - 4:end]
    txid = sha256d(stripped)
    wtxid = sha256d(raw) if has_witness else txid
    return Tx(version, vin, vout, locktime, bytes(raw), txid, wtxid, has_witness)


def check_tx_structure(tx: Tx, *, allow_coinbase: bool = False) -> Optional[str]:
    """فحوص بنيوية فقط (ليست تحقق Script/UTXO). تعيد None عند النجاح أو سبب الرفض."""
    if len(tx.raw) > MAX_BLOCK_SIZE:
        return "tx_too_large"
    total = 0
    for o in tx.vout:
        if o.value < 0 or o.value > MAX_MONEY:
            return "bad_output_value"
        total += o.value
        if total > MAX_MONEY:
            return "total_out_too_large"
    seen = set()
    for i in tx.vin:
        key = (i.prev_txid, i.prev_index)
        if key in seen:
            return "duplicate_inputs"
        seen.add(key)
    if tx.is_coinbase():
        if not allow_coinbase:
            return "unexpected_coinbase"
        if not 2 <= len(tx.vin[0].script_sig) <= 100:
            return "bad_coinbase_length"
    else:
        if any(i.prev_txid == b"\x00" * 32 and i.prev_index == 0xFFFFFFFF for i in tx.vin):
            return "null_prevout"
    return None


def parse_tx(raw: bytes) -> Tx:
    if len(raw) > MAX_BLOCK_SIZE:
        raise ParseError("tx_too_large")
    r = Reader(raw)
    tx = parse_tx_from(r)
    if r.remaining():
        raise ParseError("trailing_bytes")
    return tx


# ---------------------------------------------------------------------------
# الكتل
# ---------------------------------------------------------------------------
def bits_to_target(bits: int) -> int:
    exp, mant = bits >> 24, bits & 0x007FFFFF
    if bits & 0x00800000:
        raise ValueError("negative_target")
    return mant >> (8 * (3 - exp)) if exp <= 3 else mant << (8 * (exp - 3))


def merkle_root_of(txids: List[bytes]) -> Tuple[bytes, bool]:
    """جذر Merkle + علم التعديل (CVE-2012-2459: زوج متطابق في أي مستوى)."""
    if not txids:
        raise ValueError("no_transactions")
    layer, mutated = list(txids), False
    while len(layer) > 1:
        for i in range(0, len(layer) - 1, 2):
            if layer[i] == layer[i + 1]:
                mutated = True
        if len(layer) % 2:
            layer.append(layer[-1])
        layer = [sha256d(layer[i] + layer[i + 1]) for i in range(0, len(layer), 2)]
    return layer[0], mutated


@dataclass
class BtcBlock:
    version: int
    prev: bytes
    merkle: bytes
    time: int
    bits: int
    nonce: int
    txs: List[Tx]
    raw: bytes

    @property
    def header(self) -> bytes:
        return self.raw[:80]

    def hash(self) -> bytes:
        return sha256d(self.header)

    def hash_hex(self) -> str:
        return self.hash()[::-1].hex()

    def summary(self) -> Dict[str, Any]:
        return {"hash": self.hash_hex(), "prev": self.prev[::-1].hex(), "time": self.time,
                "bits": f"{self.bits:08x}", "tx_count": len(self.txs), "size": len(self.raw)}


def parse_block(raw: bytes) -> BtcBlock:
    if len(raw) < 81 or len(raw) > MAX_BLOCK_SIZE:
        raise ParseError("bad_block_size")
    r = Reader(raw)
    version = struct.unpack("<i", r.read(4))[0]
    prev, merkle = r.read(32), r.read(32)
    t, bits, nonce = r.u32(), r.u32(), r.u32()
    n = r.count(MAX_BLOCK_SIZE // 60)
    if n == 0:
        raise ParseError("no_transactions")
    txs = [parse_tx_from(r) for _ in range(n)]
    if r.remaining():
        raise ParseError("trailing_bytes")
    return BtcBlock(version, prev, merkle, t, bits, nonce, txs, bytes(raw))


def check_block(block: BtcBlock, net: NetParams, now: Optional[float] = None) -> Optional[str]:
    """PoW + بنية + Merkle. لا تتحقق من الصعوبة المتوقعة ولا Scripts ولا UTXO."""
    try:
        target = bits_to_target(block.bits)
        limit = bits_to_target(net.pow_limit_bits)
    except ValueError:
        return "bad_bits"
    if target <= 0 or target > limit:
        return "target_above_pow_limit"
    if net.min_difficulty > 0 and target * net.min_difficulty > limit:
        return "difficulty_below_floor"
    if int.from_bytes(block.hash(), "little") > target:
        return "insufficient_pow"
    if block.time > (now if now is not None else time.time()) + MAX_FUTURE_BLOCK_TIME:
        return "time_too_far_in_future"
    if not block.txs[0].is_coinbase():
        return "first_tx_not_coinbase"
    for tx in block.txs[1:]:
        if tx.is_coinbase():
            return "multiple_coinbase"
    for i, tx in enumerate(block.txs):
        why = check_tx_structure(tx, allow_coinbase=(i == 0))
        if why:
            return f"bad_tx:{why}"
    root, mutated = merkle_root_of([t.txid for t in block.txs])
    if root != block.merkle:
        return "bad_merkle_root"
    if mutated:
        return "merkle_mutated"
    return None


# ---------------------------------------------------------------------------
# مخزن المعاملات الخفيف
# ---------------------------------------------------------------------------
class TxPool:
    """mempool خفيف محدود (عدد وبايتات) — بلا تحقق UTXO، هدفه تسليم المعاملات الواردة لبقية NSM."""

    def __init__(self, max_txs: int = 5_000, max_bytes: int = 50_000_000):
        self.max_txs, self.max_bytes = max_txs, max_bytes
        self._txs: "OrderedDict[bytes, Tx]" = OrderedDict()
        self._bytes = 0

    def __len__(self) -> int:
        return len(self._txs)

    def __contains__(self, txid: bytes) -> bool:
        return txid in self._txs

    def get(self, txid: bytes) -> Optional[Tx]:
        return self._txs.get(txid)

    def add(self, tx: Tx) -> bool:
        if tx.txid in self._txs:
            return False
        self._txs[tx.txid] = tx
        self._bytes += len(tx.raw)
        while len(self._txs) > self.max_txs or self._bytes > self.max_bytes:
            _, old = self._txs.popitem(last=False)
            self._bytes -= len(old.raw)
        return tx.txid in self._txs

    @property
    def size_bytes(self) -> int:
        return self._bytes


class _Seen:
    """ذاكرة محدودة للمعرّفات التي سبق طلبها/رؤيتها."""

    def __init__(self, cap: int = 100_000):
        self.cap = cap
        self._d: "OrderedDict[bytes, None]" = OrderedDict()

    def add(self, k: bytes) -> bool:
        if k in self._d:
            return False
        self._d[k] = None
        if len(self._d) > self.cap:
            self._d.popitem(last=False)
        return True

    def __contains__(self, k: bytes) -> bool:
        return k in self._d


# ---------------------------------------------------------------------------
# القرين
# ---------------------------------------------------------------------------
class PeerConnection:
    def __init__(self, gateway: "BitcoinGateway", reader: asyncio.StreamReader,
                 writer: asyncio.StreamWriter, *, inbound: bool, addr: str):
        self.gw = gateway
        self.reader, self.writer = reader, writer
        self.inbound, self.addr = inbound, addr
        self.info: Dict[str, Any] = {}
        self.ready = False
        self.wants_headers = False
        self.relay_txs = True
        self.sent_verack = False
        self.got_verack = False
        self.got_version = False
        self.connected_at = time.time()
        self.last_recv = time.time()
        self._write_lock = asyncio.Lock()
        self._inv_window_start = time.monotonic()
        self._inv_window_count = 0
        self.misbehavior = 0

    async def send(self, command: str, payload: bytes = b"") -> None:
        async with self._write_lock:
            self.writer.write(encode_message(self.gw.net.magic, command, payload))
            await self.writer.drain()

    async def _recv(self, timeout: Optional[float]) -> Tuple[str, bytes]:
        header = await asyncio.wait_for(self.reader.readexactly(24), timeout)
        command, length, checksum = decode_header(header, self.gw.net.magic)
        payload = await asyncio.wait_for(self.reader.readexactly(length), 60.0) if length else b""
        if sha256d(payload)[:4] != checksum:
            raise ParseError("bad_checksum")
        self.last_recv = time.time()
        return command, payload

    def penalize(self, points: int, why: str) -> None:
        self.misbehavior += points
        logger.debug("btc peer %s misbehavior +%d (%s)", self.addr, points, why)
        if self.misbehavior >= 100:
            raise ParseError(f"banned:{why}")

    async def run(self) -> None:
        try:
            await self._handshake()
            self.gw._on_ready(self)
            ping_task = asyncio.create_task(self._ping_loop())
            try:
                while True:
                    command, payload = await self._recv(IDLE_TIMEOUT)
                    await self._dispatch(command, payload)
            finally:
                ping_task.cancel()
        except (asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError, OSError):
            pass
        except ParseError as exc:
            self.gw.stats["protocol_errors"] += 1
            logger.info("btc peer %s dropped: %s", self.addr, exc)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.gw.stats["internal_errors"] += 1
            logger.exception("btc peer %s error", self.addr)
        finally:
            self.ready = False
            try:
                self.writer.close()
            except Exception:
                pass

    async def _handshake(self) -> None:
        deadline = time.monotonic() + HANDSHAKE_TIMEOUT
        if not self.inbound:
            await self._send_version()
        while not (self.got_version and self.got_verack):
            command, payload = await self._recv(max(0.1, deadline - time.monotonic()))
            if command == "version":
                if self.got_version:
                    raise ParseError("duplicate_version")
                info = parse_version(payload)
                if info["nonce"] in self.gw._my_nonces:
                    raise ParseError("connected_to_self")
                if info["version"] < 70015:
                    raise ParseError("version_too_old")
                self.info, self.got_version = info, True
                self.relay_txs = info["relay"]
                if self.inbound:
                    await self._send_version()
                await self.send("verack")
                self.sent_verack = True
            elif command == "verack":
                self.got_verack = True
            elif command in ("wtxidrelay", "sendaddrv2", "sendcmpct", "feefilter", "sendheaders"):
                continue          # ميزات اختيارية لا نعلنها؛ نتجاهل
            else:
                raise ParseError(f"unexpected_before_handshake:{command}")
        self.ready = True
        await self.send("sendheaders")

    async def _send_version(self) -> None:
        nonce = random.getrandbits(64)
        self.gw._my_nonces.add(nonce)
        host, port = self.addr.rsplit(":", 1)
        await self.send("version", build_version(nonce=nonce, start_height=self.gw.start_height,
                                                 peer_ip=host if host.count(".") == 3 else "0.0.0.0",
                                                 peer_port=int(port) if port.isdigit() else 0))

    async def _ping_loop(self) -> None:
        while True:
            await asyncio.sleep(PING_INTERVAL)
            await self.send("ping", struct.pack("<Q", random.getrandbits(64)))

    async def _dispatch(self, command: str, payload: bytes) -> None:
        gw = self.gw
        if command == "ping":
            await self.send("pong", payload[:8] if len(payload) >= 8 else payload)
        elif command == "sendheaders":
            self.wants_headers = True
        elif command == "inv":
            await self._on_inv(parse_inv(payload))
        elif command == "tx":
            await self._on_tx(payload)
        elif command == "block":
            await self._on_block(payload)
        elif command == "getdata":
            await self._on_getdata(parse_inv(payload))
        elif command == "getheaders":
            await self.send("headers", encode_varint(0))      # لا نخدم سلسلة ترويسات
        elif command == "getblocks":
            pass
        elif command in ("addr", "addrv2"):
            gw._on_addr(payload, command)
        elif command == "getaddr":
            await self.send("addr", encode_varint(0))
        elif command in ("pong", "notfound", "reject", "headers", "feefilter", "sendcmpct",
                         "wtxidrelay", "sendaddrv2", "mempool", "cmpctblock", "blocktxn", "getblocktxn"):
            pass
        else:
            gw.stats["ignored_messages"] += 1

    async def _on_inv(self, items: List[Tuple[int, bytes]]) -> None:
        gw = self.gw
        now = time.monotonic()
        if now - self._inv_window_start > 60:
            self._inv_window_start, self._inv_window_count = now, 0
        self._inv_window_count += len(items)
        if self._inv_window_count > 20_000:
            self.penalize(50, "inv_flood")
            return
        want: List[Tuple[int, bytes]] = []
        for typ, h in items:
            base = typ & ~MSG_WITNESS_FLAG
            if base == MSG_TX and gw.collect_txs and self.relay_txs:
                if h not in gw.pool and gw._seen_tx.add(h):
                    want.append((MSG_WITNESS_TX, h))
            elif base == MSG_BLOCK and gw.collect_blocks:
                if gw._seen_block.add(h):
                    want.append((MSG_WITNESS_BLOCK, h))
        if want:
            gw.stats["getdata_sent"] += len(want)
            await self.send("getdata", build_inv(want[:MAX_INV_ITEMS]))

    async def _on_tx(self, payload: bytes) -> None:
        gw = self.gw
        try:
            tx = parse_tx(payload)
        except ParseError as exc:
            self.penalize(20, f"bad_tx:{exc}")
            return
        why = check_tx_structure(tx)
        if why:
            gw.stats["tx_rejected"] += 1
            self.penalize(10, why)
            return
        gw.stats["tx_received"] += 1
        if gw.pool.add(tx):
            await gw._emit("tx", tx.summary() | {"hex": tx.raw.hex(), "from": self.addr,
                                                   "verification": "structure_only"})

    async def _on_block(self, payload: bytes) -> None:
        gw = self.gw
        try:
            block = parse_block(payload)
        except ParseError as exc:
            self.penalize(30, f"bad_block:{exc}")
            return
        why = check_block(block, gw.net)
        if why:
            gw.stats["block_rejected"] += 1
            self.penalize(50, why)
            return
        gw.stats["block_received"] += 1
        for tx in block.txs[1:]:
            gw.pool._txs.pop(tx.txid, None)
        await gw._emit("block", block.summary() | {"from": self.addr, "verification": "header_pow+merkle"})

    async def _on_getdata(self, items: List[Tuple[int, bytes]]) -> None:
        gw = self.gw
        missing: List[Tuple[int, bytes]] = []
        for typ, h in items[:MAX_INV_ITEMS]:
            base = typ & ~MSG_WITNESS_FLAG
            if base == MSG_TX and h in gw._outbound_tx:
                tx = gw._outbound_tx[h]
                data = tx.raw if typ & MSG_WITNESS_FLAG else _strip_witness(tx)
                await self.send("tx", data)
                gw.stats["tx_served"] += 1
                gw._served_tx.setdefault(h, set()).add(self.addr)
            elif base == MSG_BLOCK and h in gw._outbound_blocks:
                await self.send("block", gw._outbound_blocks[h].raw)
                gw.stats["blocks_served"] += 1
                gw._served_block.setdefault(h, set()).add(self.addr)
            else:
                missing.append((typ, h))
        if missing:
            await self.send("notfound", build_inv(missing))


def _strip_witness(tx: Tx) -> bytes:
    if not tx.has_witness:
        return tx.raw
    out = [struct.pack("<i", tx.version), encode_varint(len(tx.vin))]
    for i in tx.vin:
        out += [i.prev_txid, struct.pack("<I", i.prev_index), encode_varint(len(i.script_sig)),
                i.script_sig, struct.pack("<I", i.sequence)]
    out.append(encode_varint(len(tx.vout)))
    for o in tx.vout:
        out += [struct.pack("<q", o.value), encode_varint(len(o.script_pubkey)), o.script_pubkey]
    out.append(struct.pack("<I", tx.locktime))
    return b"".join(out)


# ---------------------------------------------------------------------------
# البوابة
# ---------------------------------------------------------------------------
EventCallback = Callable[[str, Dict[str, Any]], Awaitable[None] | None]


class BitcoinGateway:
    def __init__(self, network: str = "mainnet", *, max_outbound: int = 8, max_inbound: int = 8,
                 peers: Optional[List[str]] = None, listen_host: str = "0.0.0.0",
                 listen_port: Optional[int] = None, on_event: Optional[EventCallback] = None,
                 collect_txs: bool = True, collect_blocks: bool = True, start_height: int = 0,
                 connect_timeout: float = 10.0):
        self.net = get_network(network)
        self.max_outbound, self.max_inbound = max(0, max_outbound), max(0, max_inbound)
        self.fixed_peers = list(peers or [])
        self.listen_host, self.listen_port = listen_host, listen_port
        self.on_event = on_event
        self.collect_txs, self.collect_blocks = collect_txs, collect_blocks
        self.start_height = start_height
        self.connect_timeout = connect_timeout
        self.pool = TxPool()
        self.stats: Dict[str, int] = {k: 0 for k in (
            "connections_out", "connections_in", "connect_failures", "protocol_errors", "internal_errors",
            "tx_received", "tx_rejected", "block_received", "block_rejected", "getdata_sent",
            "tx_served", "blocks_served", "tx_broadcast", "blocks_submitted", "ignored_messages",
            "addr_learned")}
        self._peers: Dict[str, PeerConnection] = {}
        self._known_addrs: List[Tuple[str, int]] = []
        self._banned: Dict[str, float] = {}
        self._tasks: set = set()
        self._server: Optional[asyncio.AbstractServer] = None
        self._manager: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()
        self._my_nonces: set = set()
        self._seen_tx, self._seen_block = _Seen(), _Seen(10_000)
        self._outbound_tx: "OrderedDict[bytes, Tx]" = OrderedDict()
        self._outbound_blocks: "OrderedDict[bytes, BtcBlock]" = OrderedDict()
        self._served_tx: Dict[bytes, set] = {}
        self._served_block: Dict[bytes, set] = {}

    # --- دورة الحياة ------------------------------------------------------
    async def start(self) -> None:
        self._stop.clear()
        if self.listen_port is not None and self.max_inbound > 0:
            self._server = await asyncio.start_server(self._accept, self.listen_host, self.listen_port)
            sock = self._server.sockets[0].getsockname()
            self.listen_port = sock[1]
        self._manager = asyncio.create_task(self._manage())

    async def stop(self) -> None:
        self._stop.set()
        if self._server:
            self._server.close()
            await self._server.wait_closed()
        if self._manager:
            self._manager.cancel()
        for t in list(self._tasks):
            t.cancel()
        await asyncio.gather(*self._tasks, *( [self._manager] if self._manager else []), return_exceptions=True)
        self._peers.clear()

    def _spawn(self, coro) -> asyncio.Task:
        t = asyncio.create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        return t

    async def _manage(self) -> None:
        backoff = 2.0
        while not self._stop.is_set():
            try:
                outbound = [p for p in self._peers.values() if not p.inbound]
                need = self.max_outbound - len(outbound)
                if need > 0:
                    candidates = await self._candidates(need * 3)
                    started = 0
                    for host, port in candidates:
                        key = f"{host}:{port}"
                        if key in self._peers or self._banned.get(host, 0) > time.time():
                            continue
                        self._spawn(self._connect(host, port))
                        started += 1
                        if started >= need:
                            break
                    backoff = 2.0 if started else min(backoff * 2, 60.0)
                await asyncio.wait_for(self._stop.wait(), timeout=max(5.0, backoff))
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("btc manager error")
                await asyncio.sleep(5)

    async def _candidates(self, n: int) -> List[Tuple[int, int] | Tuple[str, int]]:
        out: List[Tuple[str, int]] = []
        for p in self.fixed_peers:
            host, _, port = p.rpartition(":")
            out.append((host or p, int(port) if host and port.isdigit() else self.net.port))
        pool = list(self._known_addrs)
        random.shuffle(pool)
        out += pool[:n]
        if len(out) < n and self.net.seeds:
            loop = asyncio.get_running_loop()
            for seed in random.sample(self.net.seeds, min(3, len(self.net.seeds))):
                try:
                    infos = await asyncio.wait_for(
                        loop.getaddrinfo(seed, self.net.port, family=2, type=1), 10.0)
                except Exception:
                    continue
                ips = list({i[4][0] for i in infos})
                random.shuffle(ips)
                out += [(ip, self.net.port) for ip in ips[:n]]
        return out

    async def _connect(self, host: str, port: int) -> None:
        key = f"{host}:{port}"
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), self.connect_timeout)
        except Exception:
            self.stats["connect_failures"] += 1
            self._banned[host] = time.time() + 120
            return
        peer = PeerConnection(self, reader, writer, inbound=False, addr=key)
        self._peers[key] = peer
        self.stats["connections_out"] += 1
        try:
            await peer.run()
        finally:
            self._peers.pop(key, None)
            if peer.misbehavior >= 100:
                self._banned[host] = time.time() + 24 * 3600
            elif not peer.ready and not peer.got_verack:
                self._banned[host] = time.time() + 300

    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        sock = writer.get_extra_info("peername") or ("?", 0)
        key = f"{sock[0]}:{sock[1]}"
        if sum(1 for p in self._peers.values() if p.inbound) >= self.max_inbound \
                or self._banned.get(sock[0], 0) > time.time():
            writer.close()
            return
        peer = PeerConnection(self, reader, writer, inbound=True, addr=key)
        self._peers[key] = peer
        self.stats["connections_in"] += 1
        try:
            await peer.run()
        finally:
            self._peers.pop(key, None)

    def _on_ready(self, peer: PeerConnection) -> None:
        logger.info("btc peer ready %s (%s, height=%s)", peer.addr,
                    peer.info.get("user_agent"), peer.info.get("start_height"))

    def _on_addr(self, payload: bytes, command: str) -> None:
        if command != "addr":
            return                         # addrv2 غير مُعلَن عنه من طرفنا
        try:
            r = Reader(payload)
            n = r.count(MAX_ADDR_ITEMS)
            for _ in range(n):
                r.read(4)
                r.read(8)
                ip = r.read(16)
                port = struct.unpack(">H", r.read(2))[0]
                if ip[:12] == b"\x00" * 10 + b"\xff\xff" and port and len(self._known_addrs) < 2_000:
                    a = ".".join(str(b) for b in ip[12:])
                    if (a, port) not in self._known_addrs and not a.startswith(("0.", "127.", "10.", "192.168.")):
                        self._known_addrs.append((a, port))
                        self.stats["addr_learned"] += 1
        except ParseError:
            pass

    async def _emit(self, kind: str, data: Dict[str, Any]) -> None:
        if not self.on_event:
            return
        try:
            res = self.on_event(kind, data)
            if asyncio.iscoroutine(res):
                await res
        except Exception:
            logger.exception("btc on_event callback failed")

    # --- البث ----------------------------------------------------------------
    def _ready_peers(self) -> List[PeerConnection]:
        return [p for p in self._peers.values() if p.ready]

    async def broadcast_tx(self, raw_hex: str) -> Dict[str, Any]:
        """يتحقق بنيوياً من معاملة خام ثم يعلن عنها (inv) لكل الأقران الجاهزين. لا يتحقق من Script/UTXO."""
        try:
            tx = parse_tx(bytes.fromhex(raw_hex.strip()))
        except (ValueError, ParseError) as exc:
            return {"ok": False, "error": f"invalid_tx:{exc}"}
        why = check_tx_structure(tx)
        if why:
            return {"ok": False, "error": f"invalid_tx:{why}"}
        self._outbound_tx[tx.txid] = tx
        while len(self._outbound_tx) > 1_000:
            self._outbound_tx.popitem(last=False)
        self._seen_tx.add(tx.txid)
        peers = [p for p in self._ready_peers() if p.relay_txs]
        inv = build_inv([(MSG_TX, tx.txid)])
        sent = await self._send_all(peers, "inv", inv)
        self.stats["tx_broadcast"] += 1
        return {"ok": True, "txid": tx.txid_hex, "announced_to": sent, "ready_peers": len(peers),
                "note": "announced_not_confirmed; peers fetch via getdata, see tx_served in status()"}

    async def submit_block(self, raw_hex: str) -> Dict[str, Any]:
        """يتحقق (PoW + Merkle + بنية) من كتلة خام ثم يعلن عنها: headers لمن طلبها وإلا inv. لا مسح UTXO/Script."""
        try:
            block = parse_block(bytes.fromhex(raw_hex.strip()))
        except (ValueError, ParseError) as exc:
            return {"ok": False, "error": f"invalid_block:{exc}"}
        why = check_block(block, self.net)
        if why:
            return {"ok": False, "error": f"invalid_block:{why}", "hash": block.hash_hex()}
        h = block.hash()
        self._outbound_blocks[h] = block
        while len(self._outbound_blocks) > 8:
            self._outbound_blocks.popitem(last=False)
        self._seen_block.add(h)
        peers = self._ready_peers()
        hdr_msg = encode_varint(1) + block.header + b"\x00"
        sent = 0
        for p in peers:
            try:
                if p.wants_headers:
                    await p.send("headers", hdr_msg)
                else:
                    await p.send("inv", build_inv([(MSG_BLOCK, h)]))
                sent += 1
            except Exception:
                continue
        self.stats["blocks_submitted"] += 1
        return {"ok": True, "hash": block.hash_hex(), "announced_to": sent, "ready_peers": len(peers),
                "note": "announced_not_accepted; a peer must fetch it and fully validate (real PoW at network difficulty)"}

    @staticmethod
    async def _send_all(peers: List[PeerConnection], command: str, payload: bytes) -> int:
        results = await asyncio.gather(*(p.send(command, payload) for p in peers), return_exceptions=True)
        return sum(1 for r in results if not isinstance(r, BaseException))

    # --- الحالة ---------------------------------------------------------------
    def status(self) -> Dict[str, Any]:
        peers = [{"addr": p.addr, "inbound": p.inbound, "ready": p.ready,
                  "user_agent": p.info.get("user_agent"), "start_height": p.info.get("start_height")}
                 for p in self._peers.values()]
        return {"network": self.net.name, "listen_port": self.listen_port,
                "peers_ready": sum(1 for p in peers if p["ready"]), "peers": peers,
                "mempool_txs": len(self.pool), "mempool_bytes": self.pool.size_bytes,
                "served_tx": {h[::-1].hex(): len(v) for h, v in self._served_tx.items()},
                "served_blocks": {h[::-1].hex(): len(v) for h, v in self._served_block.items()},
                "stats": dict(self.stats),
                "verification_level": "structure+pow_only (not a full validating node)"}


def btc_p2p_enabled(cli_override: Optional[bool] = None, env_value: Optional[str] = None) -> bool:
    """معطّلة افتراضياً: الاتصال بشبكة Bitcoin الحقيقية قرار صريح."""
    if cli_override is not None:
        return bool(cli_override)
    return str(env_value or "").strip().lower() in {"1", "true", "yes", "on"}


def gateway_from_env(on_event: Optional[EventCallback] = None) -> BitcoinGateway:
    peers = [p.strip() for p in os.getenv("NSM_BTC_PEERS", "").split(",") if p.strip()]
    listen = os.getenv("NSM_BTC_LISTEN_PORT", "").strip()
    return BitcoinGateway(
        os.getenv("NSM_BTC_NETWORK", "mainnet"),
        max_outbound=int(os.getenv("NSM_BTC_MAX_OUTBOUND", "8")),
        peers=peers, listen_port=int(listen) if listen.isdigit() else None, on_event=on_event)
