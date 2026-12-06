#!/usr/bin/env python3
"""حارس عقدة NSM: يشغّل ai.node_launcher كعملية فرعية ويُبقيها حيّة.

لماذا: Colab/Termux/أي جهاز لا يعيد تشغيل العقدة إذا ماتت، والنداء الخارجي (UptimeRobot) يُبقي المسار
نشطاً لكنه لا يُحيي عملية ميتة. الحارس يفحص كل `--interval` ثانية:
  1) هل العملية الفرعية ما زالت حيّة؟
  2) هل GET /health يعيد 200 و ok != false؟ (بعد فترة سماح `--grace` للإقلاع)
  3) اختيارياً `--public-url`: يضرب الرابط العام (نفق cloudflared) كنبضة نشاط ويسجّل نجاحه فقط،
     ولا يُعاد التشغيل بسببه (انقطاع النفق ليس عيباً في العملية؛ الرابط قد يتغيّر عند كل إعادة تشغيل).
عند موت العملية أو فشل /health عدد `--fail-threshold` مرات متتالية: يوقف العملية (SIGTERM ثم SIGKILL)
ويعيد تشغيلها بتراجع أُسّي (backoff) حتى `--max-backoff`، وبحدّ `--max-restarts` خلال `--window` ثانية
فإن تجاوزه يتوقف بدل حلقة إعادة تشغيل لا نهائية (يخرج برمز 3).

مثال (Colab/Termux):
  python scripts/node_watchdog.py --id nsm_w1 --port 7860 --seed-host HOST --seed-port 7860 \
      --data-dir /content/nsm_data --public-url https://xxxx.trycloudflare.com/health
ما بعد `--` يُمرَّر كما هو إلى المُطلِق (مثلاً: -- --no-auth).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent


def check_health(url: str, timeout: float) -> bool:
    """200 وJSON ok != false (نفس معيار scripts/monitor_seed_health.py)."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            payload = json.loads(resp.read().decode("utf-8"))
            return not (isinstance(payload, dict) and payload.get("ok", True) is False)
    except (OSError, ValueError, TypeError):
        return False


def ping_url(url: str, timeout: float) -> bool:
    """نبضة نشاط: أي رد HTTP فعلي يعني أن المسار حي."""
    try:
        with urllib.request.urlopen(url, timeout=timeout):
            return True
    except urllib.error.HTTPError:
        return True
    except OSError:
        return False


class Watchdog:
    def __init__(self, cmd: List[str], health_url: str, *, interval: float = 15.0, grace: float = 45.0,
                 fail_threshold: int = 3, health_timeout: float = 5.0, backoff_start: float = 2.0,
                 max_backoff: float = 120.0, max_restarts: int = 20, window: float = 3600.0,
                 public_url: Optional[str] = None, env: Optional[dict] = None, log=None):
        self.cmd = cmd
        self.health_url = health_url
        self.interval = max(0.05, interval)
        self.grace = max(0.0, grace)
        self.fail_threshold = max(1, fail_threshold)
        self.health_timeout = health_timeout
        self.backoff_start = max(0.0, backoff_start)
        self.max_backoff = max_backoff
        self.max_restarts = max_restarts
        self.window = window
        self.public_url = public_url
        self.env = env
        self._log = log or (lambda rec: print(json.dumps(rec, ensure_ascii=False), flush=True))
        self.proc: Optional[subprocess.Popen] = None
        self.restarts: List[float] = []
        self.total_restarts = 0
        self.stop_requested = False
        self._started_at = 0.0
        self._fails = 0
        self._backoff = self.backoff_start

    def log(self, event: str, **kw):
        self._log({"ts": round(time.time(), 1), "event": event, **kw})

    def start(self):
        self.proc = subprocess.Popen(self.cmd, env=self.env, cwd=str(ROOT))
        self._started_at = time.time()
        self._fails = 0
        self.log("started", pid=self.proc.pid)

    def stop_child(self, term_wait: float = 8.0):
        p = self.proc
        if p is None or p.poll() is not None:
            return
        p.terminate()
        try:
            p.wait(timeout=term_wait)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=5)

    def _restart_allowed(self) -> bool:
        now = time.time()
        self.restarts = [t for t in self.restarts if now - t < self.window]
        return len(self.restarts) < self.max_restarts

    def tick(self) -> Optional[int]:
        """خطوة فحص واحدة. يُرجع رمز خروج إذا يجب أن يتوقف الحارس، وإلا None."""
        if self.proc is None:
            self.start()
            return None
        reason = None
        rc = self.proc.poll()
        if rc is not None:
            reason = f"process_exited rc={rc}"
        elif time.time() - self._started_at >= self.grace:
            if check_health(self.health_url, self.health_timeout):
                self._fails = 0
                self._backoff = self.backoff_start
            else:
                self._fails += 1
                self.log("health_fail", consecutive=self._fails)
                if self._fails >= self.fail_threshold:
                    reason = f"health_failed x{self._fails}"
        if self.public_url and reason is None:
            self.log("public_ping", ok=ping_url(self.public_url, self.health_timeout))
        if reason is None:
            return None
        if not self._restart_allowed():
            self.log("giving_up", reason=reason, restarts_in_window=len(self.restarts))
            self.stop_child()
            return 3
        self.log("restarting", reason=reason, backoff=self._backoff)
        self.stop_child()
        time.sleep(self._backoff)
        self._backoff = min(self.max_backoff, max(self._backoff, 0.5) * 2)
        self.restarts.append(time.time())
        self.total_restarts += 1
        self.start()
        return None

    def run(self, max_ticks: Optional[int] = None) -> int:
        n = 0
        try:
            while not self.stop_requested:
                code = self.tick()
                if code is not None:
                    return code
                n += 1
                if max_ticks is not None and n >= max_ticks:
                    break
                time.sleep(self.interval)
        finally:
            self.stop_child()
            self.log("stopped", total_restarts=self.total_restarts)
        return 0


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: List[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description="حارس عقدة NSM")
    ap.add_argument("--id", required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--seed-host")
    ap.add_argument("--seed-port", type=int)
    ap.add_argument("--data-dir")
    ap.add_argument("--health-url", help="الافتراضي http://127.0.0.1:PORT/health")
    ap.add_argument("--public-url", help="رابط عام اختياري (نفق) يُضرب كنبضة نشاط فقط")
    ap.add_argument("--interval", type=float, default=15.0)
    ap.add_argument("--grace", type=float, default=45.0)
    ap.add_argument("--fail-threshold", type=int, default=3)
    ap.add_argument("--max-backoff", type=float, default=120.0)
    ap.add_argument("--max-restarts", type=int, default=20)
    ap.add_argument("--window", type=float, default=3600.0)
    a = ap.parse_args(argv)

    cmd = [sys.executable, "-m", "ai.node_launcher", "--id", a.id, "--host", a.host, "--port", str(a.port)]
    if a.seed_host:
        cmd += ["--seed-host", a.seed_host]
    if a.seed_port:
        cmd += ["--seed-port", str(a.seed_port)]
    if a.data_dir:
        cmd += ["--data-dir", a.data_dir]
    cmd += extra
    probe_host = "127.0.0.1" if a.host in ("0.0.0.0", "::") else a.host
    wd = Watchdog(cmd, a.health_url or f"http://{probe_host}:{a.port}/health", interval=a.interval,
                  grace=a.grace, fail_threshold=a.fail_threshold, max_backoff=a.max_backoff,
                  max_restarts=a.max_restarts, window=a.window, public_url=a.public_url,
                  env=os.environ.copy())

    def _stop(signum, _frame):
        wd.stop_requested = True
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    return wd.run()


if __name__ == "__main__":
    raise SystemExit(main())
