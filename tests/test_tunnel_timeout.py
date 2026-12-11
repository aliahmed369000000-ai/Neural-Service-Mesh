# -*- coding: utf-8 -*-
"""مهلة نفق Cloudflare قابلة للضبط + تشخيص الفشل (ثنائي cloudflared وهمي بلا إنترنت)."""
import asyncio
import os
import stat
import tempfile
import unittest
from unittest import mock

from ai import node_launcher as nl


def _fake_cloudflared(d: str, body: str) -> None:
    p = os.path.join(d, "cloudflared")
    with open(p, "w") as f:
        f.write("#!/bin/sh\n" + body + "\n")
    os.chmod(p, os.stat(p).st_mode | stat.S_IEXEC)


class TestTunnelTimeout(unittest.IsolatedAsyncioTestCase):
    async def _run(self, body, **kw):
        with tempfile.TemporaryDirectory() as d:
            _fake_cloudflared(d, body)
            with mock.patch.dict(os.environ, {"PATH": d + os.pathsep + os.environ["PATH"], **kw.pop("env", {})}):
                proc, host = await nl._start_cloudflare_tunnel(1234, **kw)
            if proc is not None and proc.returncode is None:
                proc.kill()
                await proc.wait()
            return proc, host

    async def test_late_url_captured_with_enough_timeout(self):
        _, host = await self._run("sleep 1; echo 'https://abc-def.trycloudflare.com'; sleep 5", timeout=5)
        self.assertEqual(host, "abc-def.trycloudflare.com")

    async def test_short_timeout_misses_late_url_and_logs_tail(self):
        with self.assertLogs(nl.logger, level="WARNING") as cm:
            _, host = await self._run("echo 'ERR dial tcp: i/o timeout'; sleep 5", timeout=0.7)
        self.assertIsNone(host)
        self.assertTrue(any("i/o timeout" in m for m in cm.output), cm.output)

    async def test_env_timeout_default_and_bad_value(self):
        _, host = await self._run("sleep 1; echo 'https://x-y.trycloudflare.com'; sleep 5", env={"NSM_TUNNEL_TIMEOUT": "5"})
        self.assertEqual(host, "x-y.trycloudflare.com")
        _, host = await self._run("echo 'https://z.trycloudflare.com'; sleep 5", env={"NSM_TUNNEL_TIMEOUT": "abc"})
        self.assertEqual(host, "z.trycloudflare.com")           # قيمة تالفة ⇒ الافتراضي 60 دون انهيار


if __name__ == "__main__":
    unittest.main()
