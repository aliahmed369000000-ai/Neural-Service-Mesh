"""حارس العقدة: يعيد تشغيل العملية الميتة أو التي يفشل /health فيها، ويتوقف عند حلقة إعادة تشغيل مفرطة.
عمليات فرعية حقيقية وخادم HTTP حقيقي (لا محاكاة)؛ المُطلِق الحقيقي مغطّى بالتجربة الحيّة في الكوميت."""
import socket
import sys
import textwrap
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from scripts.node_watchdog import Watchdog  # noqa: E402


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _child(tmp_path, port, behaviour):
    """behaviour: ok | die_fast | sick (يرد 500 على /health) | sick_once (يمرض في أول تشغيل فقط)"""
    marker = tmp_path / "ran_before"
    code = textwrap.dedent(f"""
        import http.server, os, sys, json
        marker = {str(marker)!r}
        first = not os.path.exists(marker); open(marker, "a").close()
        beh = {behaviour!r}
        if beh == "die_fast" or (beh == "die_once" and first):
            sys.exit(7)
        sick = beh == "sick" or (beh == "sick_once" and first)
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(500 if sick else 200); self.send_header("Content-Type","application/json"); self.end_headers()
                self.wfile.write(json.dumps({{"ok": not sick}}).encode())
            def log_message(self, *a): pass
        http.server.HTTPServer(("127.0.0.1", {port}), H).serve_forever()
    """)
    f = tmp_path / "child.py"
    f.write_text(code)
    return [sys.executable, str(f)]


def _wd(tmp_path, behaviour, **kw):
    port = _port()
    events = []
    base = dict(interval=0.2, grace=0.6, fail_threshold=2, health_timeout=1.0, backoff_start=0.1,
                max_backoff=0.4, log=events.append)
    base.update(kw)
    wd = Watchdog(_child(tmp_path, port, behaviour), f"http://127.0.0.1:{port}/health", **base)
    return wd, events, port


def test_healthy_child_is_left_alone(tmp_path):
    wd, events, port = _wd(tmp_path, "ok")
    wd.run(max_ticks=12)
    assert wd.total_restarts == 0
    assert [e["event"] for e in events].count("started") == 1


def test_dead_process_is_restarted_and_recovers(tmp_path):
    wd, events, port = _wd(tmp_path, "die_once")
    wd.run(max_ticks=14)
    assert wd.total_restarts == 1
    assert any(e["event"] == "restarting" and "process_exited" in e["reason"] for e in events)


def test_sick_health_triggers_restart_after_threshold(tmp_path):
    wd, events, port = _wd(tmp_path, "sick_once")
    wd.run(max_ticks=24)
    assert wd.total_restarts == 1
    assert any(e["event"] == "restarting" and "health_failed" in e["reason"] for e in events)


def test_gives_up_instead_of_infinite_restart_loop(tmp_path):
    wd, events, port = _wd(tmp_path, "die_fast", max_restarts=2, window=60.0)
    code = wd.run(max_ticks=60)
    assert code == 3
    assert wd.total_restarts == 2
    assert any(e["event"] == "giving_up" for e in events)


def test_backoff_grows_and_is_capped(tmp_path):
    wd, events, port = _wd(tmp_path, "die_fast", max_restarts=5, window=60.0)
    wd.run(max_ticks=80)
    backs = [e["backoff"] for e in events if e["event"] == "restarting"]
    assert backs == sorted(backs) and max(backs) <= 0.4 and backs[-1] == 0.4


def test_child_is_terminated_on_stop(tmp_path):
    wd, events, port = _wd(tmp_path, "ok")
    wd.run(max_ticks=3)
    assert wd.proc.poll() is not None
    assert events[-1]["event"] == "stopped"
