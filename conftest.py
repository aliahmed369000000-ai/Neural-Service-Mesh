"""
conftest.py — جذر المشروع
==========================
يضيف جذر المستودع لـ sys.path تلقائياً بناءً على موقع هذا الملف نفسه (لا
مسارات مُثبَّتة يدوياً مثل "/home/claude/build" الموجودة في بعض اختبارات
ai/*.py القديمة — تلك تعمل فقط على جهاز كاتبها الأصلي، وتفشل على أي جهاز
آخر أو في أي CI). هذا الملف يجعل `import ai.xxx` و`import knowledge.xxx`
يعملان من أي مكان يُشغَّل منه pytest، بما في ذلك جهازك المحلي وGitHub Actions.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ── اختبارات async بلا اعتماد على pytest-asyncio ─────────────────────────
# pytest-asyncio غير موجود في requirements، فكانت أي دالة 'async def test_*'
# تفشل بـ"async def functions are not natively supported" وتُهمَل فعلياً من
# أي تشغيل تلقائي (وُجدت هكذا: test_unified_memory_perf وtest_distributed_mesh).
# هذا الخطّاف يشغّل الـcoroutine عبر asyncio.run فقط حين لا يوجد مكوّن إضافي
# async مفعّل (pytest-asyncio/anyio) يتولّاها، فلا يتعارض معها.
import asyncio
import inspect


def pytest_pyfunc_call(pyfuncitem):
    func = pyfuncitem.obj
    if not inspect.iscoroutinefunction(func):
        return None
    pm = pyfuncitem.config.pluginmanager
    if pm.hasplugin("asyncio") or pm.hasplugin("pytest_asyncio"):
        return None  # pytest-asyncio يتولّاها
    if pyfuncitem.get_closest_marker("anyio") is not None:
        return None  # anyio يتولّاها
    argnames = pyfuncitem._fixtureinfo.argnames
    kwargs = {name: pyfuncitem.funcargs[name] for name in argnames}
    asyncio.run(func(**kwargs))
    return True


# ── حماية ملفات الحالة المتتبَّعة من تلويث الاختبارات ────────────────────
# بعض الاختبارات تشغّل كوداً حقيقياً يكتب فوق ملفات متتبَّعة في git:
#   data/nodes.json                  ← NodeRegistry._save (test_system_hub)
#   config/continuous_learning.json  ← enable_continuous_learning (updated_at)
#   artifacts/model_training/continuous/enabled.flag ← نفس الدالة
# فيظهر الشجر "معدَّلاً" بعد كل تشغيل ويُخشى أن يدخل في commit بالخطأ (git add -A).
# نلتقط محتواها (بايتات) قبل الجلسة ونعيدها بعدها فقط — فلا يتغيّر سلوك أي اختبار
# أثناء الجلسة. NSM_TEST_KEEP_STATE=1 يعطّل الاستعادة (لمن يريد فحص مخرجات الاختبار).
import contextlib
import os

TRACKED_RUNTIME_STATE = (
    "data/nodes.json",
    "config/continuous_learning.json",
    "artifacts/model_training/continuous/enabled.flag",
)


@contextlib.contextmanager
def preserve_files(paths, root=PROJECT_ROOT):
    """يحفظ بايتات الملفات الموجودة الآن ويعيدها عند الخروج إن تغيّرت.

    ملف لم يكن موجوداً لا يُمسّ (ما يُنشأ جديداً يتولّاه .gitignore لا هذا الحارس).
    """
    snap = {}
    for rel in paths:
        p = Path(root) / rel
        try:
            if p.is_file():
                snap[p] = p.read_bytes()
        except OSError:
            pass
    try:
        yield snap
    finally:
        for p, data in snap.items():
            try:
                if not p.is_file() or p.read_bytes() != data:
                    p.write_bytes(data)
            except OSError:
                pass


import pytest  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _guard_tracked_runtime_state():
    if os.getenv("NSM_TEST_KEEP_STATE", "").strip().lower() in ("1", "true", "yes", "on"):
        yield
        return
    with preserve_files(TRACKED_RUNTIME_STATE):
        yield
