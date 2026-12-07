"""export_submission.py README rendering: --sub-tag / --sub-commit control the 제출 버전 row (template placeholders).

Run: python tests/test_export_submission.py   (also collected by pytest if installed). No git, no data.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import export_submission as E  # noqa: E402


def test_committed_template_version_row_has_placeholders():
    out = E.render_readme(E.TEMPLATE.read_text(encoding="utf-8"), "sub-20991231", "abc1234")
    rows = [ln for ln in out.splitlines() if ln.startswith(E.VERSION_ROW)]
    assert len(rows) == 1 and "sub-20991231" in rows[0] and "abc1234" in rows[0], rows


def test_args_change_version_row():
    tmpl = "# t\n| 제출 버전 | 태그 `{{SUB_TAG}}` / 커밋 `{{SUB_COMMIT}}` |\n"
    a = E.render_readme(tmpl, "A", "1")
    b = E.render_readme(tmpl, "B", "2")
    assert a != b and "`A`" in a and "`2`" in b


def test_hardcoded_version_row_is_rejected():
    for tmpl in ("| 제출 버전 | 고정 문구 |\n", "| 제출 버전 | 태그 `{{SUB_TAG}}` |\n", "no version row\n"):
        try:
            E.render_readme(tmpl, "A", "1")
        except SystemExit:
            continue
        raise AssertionError(f"accepted: {tmpl!r}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
