"""HTML report: built from the committed real results."""

import re
from pathlib import Path

import pytest

pytest.importorskip("yaml")  # the recommendation section reads data/pricing.yaml

from inferscout.report.html import CHARTS, RawHTML, build, e, main, table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def report():
    return build(ROOT, ROOT / "reports", embed_images=False, today="2026-12-06")


def test_has_every_section_and_labels(report):
    for anchor in ("fingerprint", "phase1", "charts", "quality", "predictor", "recommendation", "predictions"):
        assert f"id={anchor}>" in report, anchor
    assert "Generated 2026-12-06" in report
    assert "PREDICTION, not measured" in report and "spec, not measured" in report
    assert "41.5%" in report and "30.5%" in report  # Phase 2 accuracies
    assert "20.5 TFLOPS" in report and "241.9 GB/s" in report  # fingerprint
    assert "Pick: Qwen2.5-0.5B-Instruct on T4, concurrency 16" in report  # recomputed recommendation
    assert "SYNTHETIC: T4 price" in report  # the synthetic price is flagged, not hidden


def test_accuracy_table_is_all_ok(report):
    section = report.split("id=predictor>")[1].split("<h2")[0]
    assert section.count("<span class=ok>ok</span>") == 23 and "class=bad" not in section


def test_chart_links_resolve(report):
    srcs = re.findall(r'<img src="([^"]+)"', report)
    assert len(srcs) == len(CHARTS)
    for s in srcs:
        assert (ROOT / "reports" / s).resolve().exists(), s


def test_embedded_images_are_inline():
    html = build(ROOT, ROOT / "reports", embed_images=True, today="2026-12-06")
    assert html.count('src="data:image/png;base64,') == len(CHARTS)


def test_escaping():
    assert e("<b>&") == "&lt;b&gt;&amp;"
    t = table(["a<b"], [["<script>"], [RawHTML("<em>x</em>")]])
    assert "&lt;script&gt;" in t and "<em>x</em>" in t and "a&lt;b" in t


def test_cli_writes_file(tmp_path, capsys):
    out = tmp_path / "r" / "index.html"
    assert main(["--out", str(out)]) == 0
    assert out.read_text().startswith("<!doctype html>")
    # links are relative to the output folder, so they still resolve from there
    for s in re.findall(r'<img src="([^"]+)"', out.read_text()):
        assert (out.parent / s).resolve().exists()
