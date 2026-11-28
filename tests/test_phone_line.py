"""Clean audio vs phone line: paired per model and language, phone minus clean."""
from asr_bench.metrics.wer import WerResult
from asr_bench.report.aggregate import _phone_line
from asr_bench.report.html import _phone_line_html


def w(err, n):
    return WerResult(n, err, 0, 0, "", "")


def row(sid, ms, status="ok"):
    return {"sample_id": sid, "repeat": 0, "status": status, "phase": "sustain",
            "lat": {"headline_ms": ms}}


def test_phone_line_paired_difference_and_html():
    ids = [f"s{i}" for i in range(30)]
    groups = {("de-A", "native", 1.0): [row(s, 300) for s in ids],
              ("de-A", "twilio-eu", 1.0): [row(s, 340) for s in ids[:-1]] + [row(ids[-1], None, "timeout")]}
    wer = {}
    for i, s in enumerate(ids):
        wer[("de-A", s, "native", 1.0, 0)] = w(1, 10)                      # 10 % clean
        wer[("de-A", s, "twilio-eu", 1.0, 0)] = w(2 + i % 2, 10)            # 25 % on the phone line
    cfgs = {"de-A": {"key": "vendor-a"}}
    glang = {k: "de" for k in groups}
    out = _phone_line(groups, glang, cfgs, wer, {}, resamples=200)
    assert len(out) == 1
    r = out[0]
    assert r["model"] == "vendor-a" and r["lang"] == "de" and r["condition"] == "twilio-eu"
    assert r["n_paired"] == 29                     # the sample that failed on the phone line is not paired
    assert r["clean_wer"] == 0.1 and abs(r["phone_wer"] - 0.2483) < 1e-3
    assert r["wer_diff"]["lo"] > 0
    assert r["semantic_wer_diff"] is None
    assert r["p50_ms_diff"]["diff"] == 40
    html = _phone_line_html(out, ml=True)
    assert "Clean audio vs phone line" in html and "worse on phone" in html and "vendor-a" in html


def test_no_native_or_control_gives_no_rows():
    groups = {("A", "twilio-eu", 1.0): [row("s1", 1), row("s2", 1)]}
    assert _phone_line(groups, {k: "en" for k in groups}, {"A": {"key": "a"}}, {}, {}, 50) == []
    groups = {("C", "native", 1.0): [row("s1", 1)], ("C", "twilio-eu", 1.0): [row("s1", 1)]}
    assert _phone_line(groups, {k: "en" for k in groups}, {"C": {"key": "c", "role": "control"}}, {}, {}, 50) == []
