# -*- coding: utf-8 -*-
"""
scripts/stratum_miner.py — عامل تعدين بيتكوين (Stratum v1) يعمل على **جهاز المالك** فقط
=====================================================================================
يتصل بمجمّع (pool) ويأخذ منه المهام (mining.notify) ويبحث عن nonce ثم يسلّم «حصصاً» (shares)؛
المجمّع هو من يبني الكتلة الكاملة ويبثّها، وأجرك يُحسب من حصصك. عنوان الدفع عنوانك أنت.

حواجز (مقصودة):
  • لا يعمل داخل Colab / Kaggle / Streamlit Cloud / GitHub Actions (شروطها تمنع التعدين) ويرفض البدء هناك.
  • لا بدء إلا بـ --confirm-own-hardware: تُقرّ أن الجهاز جهازك وأن لك الإذن باستهلاك طاقته.
  • ليس مهمة شبكة: لا يُسجَّل في mesh_task_protocol، فلا تستطيع عقدة أخرى تشغيله على جهازك (انظر الاختبار).
  • لا يقرأ مفاتيح ولا يلمس ai/crypto_wallet.py؛ يحتاج عنوان استلام عاماً فقط.

الواقع الاقتصادي: بايثون ≈ 1 ميغاهاش/ث للنواة؛ هدف الشبكة أكبر بنحو 10^14 مرة؛ لن تجد كتلة، وقد تكسب
حصصاً بلا دفعة (أغلب المجمّعات لها حدّ أدنى للدفع). الاستخدام تعليمي/تجريبي.

مثال:  python scripts/stratum_miner.py --pool stratum+tcp://pool.example.com:3333 \\
          --address bc1q... --worker nsm1 --workers 2 --confirm-own-hardware
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import socket
import ssl
import struct
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

DIFF1_TARGET = 0xFFFF << 208
_BLOCKED_ENV = {
    "COLAB_GPU": "Google Colab", "COLAB_RELEASE_TAG": "Google Colab", "KAGGLE_KERNEL_RUN_TYPE": "Kaggle",
    "STREAMLIT_SHARING_MODE": "Streamlit Cloud", "STREAMLIT_RUNTIME_ENV": "Streamlit Cloud",
    "GITHUB_ACTIONS": "GitHub Actions", "CODESPACES": "GitHub Codespaces",
}


def sha256d(b: bytes) -> bytes:
    return hashlib.sha256(hashlib.sha256(b).digest()).digest()


def forbidden_platform() -> Optional[str]:
    for k, name in _BLOCKED_ENV.items():
        if os.environ.get(k):
            return name
    if "google.colab" in sys.modules or os.path.isdir("/content/sample_data"):
        return "Google Colab"
    return None


# --- التحقق من عنوان بيتكوين (Base58Check / Bech32 / Bech32m) ---
_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_B32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"


def _bech32_polymod(values: List[int]) -> int:
    gen = [0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3]
    chk = 1
    for v in values:
        top = chk >> 25
        chk = (chk & 0x1FFFFFF) << 5 ^ v
        for i in range(5):
            chk ^= gen[i] if (top >> i) & 1 else 0
    return chk


def valid_btc_address(addr: str) -> bool:
    a = addr.strip()
    if a.lower().startswith("bc1") and a == a.lower() or a.upper() == a and a.upper().startswith("BC1"):
        a = a.lower()
        pos = a.rfind("1")
        if pos < 1 or len(a) - pos - 1 < 6 or any(c not in _B32 for c in a[pos + 1:]):
            return False
        hrp = [ord(c) >> 5 for c in a[:pos]] + [0] + [ord(c) & 31 for c in a[:pos]]
        pol = _bech32_polymod(hrp + [_B32.index(c) for c in a[pos + 1:]])
        return pol in (1, 0x2BC830A3)
    if a and a[0] in "13" and all(c in _B58 for c in a):
        n = 0
        for c in a:
            n = n * 58 + _B58.index(c)
        raw = n.to_bytes(25, "big") if n.bit_length() <= 200 else b""
        pad = len(a) - len(a.lstrip("1"))
        return len(raw) == 25 and raw[:pad] == b"\x00" * pad and sha256d(raw[:21])[:4] == raw[21:]
    return False


# --- بناء ترويسة المهمة (Stratum → Bitcoin header) ---
def build_header_prefix(job: Dict[str, Any], extranonce1: str, extranonce2: str) -> bytes:
    """يعيد أول 76 بايت من الترويسة (قبل nonce)."""
    coinbase = bytes.fromhex(job["coinb1"] + extranonce1 + extranonce2 + job["coinb2"])
    root = sha256d(coinbase)
    for branch in job["merkle_branch"]:
        root = sha256d(root + bytes.fromhex(branch))
    prev = bytes.fromhex(job["prevhash"])
    prev = b"".join(prev[i:i + 4][::-1] for i in range(0, 32, 4))     # كل كلمة 4 بايت مقلوبة
    return (bytes.fromhex(job["version"])[::-1] + prev + root +
            bytes.fromhex(job["ntime"])[::-1] + bytes.fromhex(job["nbits"])[::-1])


def share_target(difficulty: float) -> int:
    if not difficulty or difficulty <= 0:
        raise ValueError("bad_difficulty")
    return min(int(DIFF1_TARGET / difficulty), (1 << 256) - 1)


def check_share(prefix: bytes, nonce: int, target: int) -> bool:
    h = sha256d(prefix + struct.pack("<I", nonce))
    return int.from_bytes(h, "little") <= target


# --- عمال البحث (عمليات منفصلة) ---
def _worker(idx: int, nworkers: int, jobs, results, job_gen, stop, hashes) -> None:
    last_gen, job, en1, en2_size, target = -1, None, "", 4, 0
    counter = 0
    while not stop.is_set():
        if job is None or last_gen != job_gen.value:
            try:
                msg = jobs.get(timeout=0.2)
            except Exception:
                continue
            job, en1, en2_size, target, last_gen = msg["job"], msg["en1"], msg["en2_size"], msg["target"], msg["gen"]
            if last_gen != job_gen.value:
                job = None
                continue
        en2 = ((counter * nworkers + idx) % (1 << (8 * en2_size))).to_bytes(en2_size, "big").hex()
        counter += 1
        base = hashlib.sha256(build_header_prefix(job, en1, en2))
        done = 0
        for nonce in range(1 << 32):
            h = base.copy()
            h.update(nonce.to_bytes(4, "little"))
            if int.from_bytes(hashlib.sha256(h.digest()).digest(), "little") <= target:
                results.put({"job_id": job["job_id"], "en2": en2, "ntime": job["ntime"], "nonce": nonce, "gen": last_gen})
            done += 1
            if done == 20000:
                with hashes.get_lock():
                    hashes.value += done
                done = 0
                if stop.is_set() or last_gen != job_gen.value:
                    break
        if done:
            with hashes.get_lock():
                hashes.value += done


class StratumMiner:
    def __init__(self, host: str, port: int, address: str, worker: str = "nsm", workers: int = 1, tls: bool = False):
        if not valid_btc_address(address):
            raise ValueError("invalid_btc_address")
        self.host, self.port, self.user, self.tls = host, port, f"{address}.{worker}", tls
        self.nworkers = max(1, min(int(workers), os.cpu_count() or 1))
        self.stats = {"accepted": 0, "rejected": 0, "jobs": 0}
        self._id = 0
        self._pending: Dict[int, str] = {}
        self._sock: Optional[socket.socket] = None
        self._difficulty = 1.0
        self.extranonce1, self.en2_size = "", 4
        self.job: Optional[Dict[str, Any]] = None

    def _send(self, method: str, params: List[Any]) -> int:
        self._id += 1
        self._pending[self._id] = method
        self._sock.sendall((json.dumps({"id": self._id, "method": method, "params": params}) + "\n").encode())
        return self._id

    def run(self, stop: threading.Event, log=print) -> None:
        raw = socket.create_connection((self.host, self.port), timeout=30)
        self._sock = ssl.create_default_context().wrap_socket(raw, server_hostname=self.host) if self.tls else raw
        self._sock.settimeout(1.0)
        ctx = mp.get_context("spawn")
        jobs_qs = [ctx.Queue() for _ in range(self.nworkers)]
        results, job_gen, mstop, hashes = ctx.Queue(), ctx.Value("i", 0), ctx.Event(), ctx.Value("q", 0)
        procs = [ctx.Process(target=_worker, args=(i, self.nworkers, jobs_qs[i], results, job_gen, mstop, hashes),
                             daemon=True) for i in range(self.nworkers)]
        for p in procs:
            p.start()
        self._send("mining.subscribe", ["nsm-stratum/1.0"])
        self._send("mining.authorize", [self.user, "x"])
        buf, t_log = b"", time.time()
        try:
            while not stop.is_set():
                try:
                    chunk = self._sock.recv(65536)
                    if not chunk:
                        raise ConnectionError("pool_closed")
                    buf += chunk
                except socket.timeout:
                    pass
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line.strip():
                        self._handle(json.loads(line), jobs_qs, job_gen, log)
                while not results.empty():
                    r = results.get()
                    if r["gen"] == job_gen.value:
                        self._send("mining.submit", [self.user, r["job_id"], r["en2"], r["ntime"], f"{r['nonce']:08x}"])
                if time.time() - t_log > 30:
                    log(f"⛏️ {hashes.value / max(time.time() - t_log, 1) / 1000:.0f} kH/s تقريباً | مقبولة {self.stats['accepted']} | مرفوضة {self.stats['rejected']}")
                    t_log = time.time()
                    hashes.value = 0
        finally:
            mstop.set()
            for p in procs:
                p.join(timeout=3)
                if p.is_alive():
                    p.terminate()
            self._sock.close()

    def _handle(self, msg: Dict[str, Any], jobs_qs, job_gen, log) -> None:
        if "method" in msg and msg["method"]:
            m, p = msg["method"], msg.get("params") or []
            if m == "mining.set_difficulty":
                self._difficulty = float(p[0])
            elif m == "mining.set_extranonce":
                self.extranonce1, self.en2_size = p[0], int(p[1])
            elif m == "mining.notify":
                keys = ("job_id", "prevhash", "coinb1", "coinb2", "merkle_branch", "version", "nbits", "ntime", "clean")
                job = dict(zip(keys, p))
                self.job = job
                self.stats["jobs"] += 1
                with job_gen.get_lock():
                    job_gen.value += 1
                    gen = job_gen.value
                for q in jobs_qs:
                    q.put({"job": job, "en1": self.extranonce1, "en2_size": self.en2_size,
                           "target": share_target(self._difficulty), "gen": gen})
            return
        method = self._pending.pop(msg.get("id"), "")
        if method == "mining.subscribe" and msg.get("result"):
            self.extranonce1, self.en2_size = msg["result"][1], int(msg["result"][2])
        elif method == "mining.authorize" and not msg.get("result"):
            raise PermissionError(f"pool_rejected_worker: {msg.get('error')}")
        elif method == "mining.submit":
            if msg.get("result"):
                self.stats["accepted"] += 1
            else:
                self.stats["rejected"] += 1
                log("حصة مرفوضة:", msg.get("error"))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="عامل Stratum لبيتكوين على جهازك الخاص")
    ap.add_argument("--pool", required=True, help="stratum+tcp://host:port أو stratum+ssl://host:port")
    ap.add_argument("--address", required=True, help="عنوان استلام بيتكوين العام الخاص بك")
    ap.add_argument("--worker", default="nsm")
    ap.add_argument("--workers", type=int, default=1, help="عدد النوى (الحدّ الأقصى عدد نوى الجهاز)")
    ap.add_argument("--confirm-own-hardware", action="store_true", help="أقرّ أن الجهاز جهازي ولي الإذن باستهلاكه")
    a = ap.parse_args(argv)
    plat = forbidden_platform()
    if plat:
        print(f"⛔ مرفوض: التعدين ممنوع على {plat}. شغّله على جهازك الشخصي.")
        return 2
    if not a.confirm_own_hardware:
        print("⛔ أضف --confirm-own-hardware للإقرار بأن الجهاز جهازك.")
        return 2
    scheme, _, rest = a.pool.partition("://")
    if scheme not in ("stratum+tcp", "stratum+ssl") or ":" not in rest:
        print("⛔ صيغة المجمّع: stratum+tcp://host:port")
        return 2
    host, _, port = rest.rstrip("/").rpartition(":")
    try:
        miner = StratumMiner(host, int(port), a.address, a.worker, a.workers, scheme == "stratum+ssl")
    except ValueError as exc:
        print("⛔", exc)
        return 2
    stop = threading.Event()
    try:
        miner.run(stop)
    except KeyboardInterrupt:
        stop.set()
    print("انتهى:", miner.stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
