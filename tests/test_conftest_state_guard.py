# -*- coding: utf-8 -*-
"""حارس conftest: يعيد ملفات الحالة المتتبَّعة التي يعدّلها كود الاختبارات، ولا يمسّ غيرها."""
from conftest import TRACKED_RUNTIME_STATE, preserve_files


def test_restores_modified_and_deleted_files(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "sub" / "b.flag"
    b.parent.mkdir()
    a.write_bytes(b'{"x": 1}')
    b.write_bytes(b"1")
    with preserve_files(["a.json", "sub/b.flag"], root=tmp_path):
        a.write_bytes(b'{"x": 999}')   # تعديل
        b.unlink()                     # حذف
    assert a.read_bytes() == b'{"x": 1}'
    assert b.read_bytes() == b"1"


def test_restores_even_when_body_raises(tmp_path):
    a = tmp_path / "a.json"
    a.write_bytes(b"orig")
    try:
        with preserve_files(["a.json"], root=tmp_path):
            a.write_bytes(b"dirty")
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert a.read_bytes() == b"orig"


def test_missing_file_is_not_created_or_touched(tmp_path):
    with preserve_files(["nope.json"], root=tmp_path) as snap:
        assert snap == {}
    assert not (tmp_path / "nope.json").exists()


def test_guard_covers_the_known_polluted_tracked_files():
    assert {"data/nodes.json", "config/continuous_learning.json"} <= set(TRACKED_RUNTIME_STATE)
