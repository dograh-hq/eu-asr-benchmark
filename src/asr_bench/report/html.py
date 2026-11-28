"""Self-contained HTML report + JSON + CSV, from `aggregate()`.

The JSON written next to the HTML is the exact aggregate; `verify` recomputes it
from SQLite and diffs [D14]. Charts are inline SVG (no network, no JS deps).
"""
from __future__ import annotations

import csv
from urllib.parse import urlparse
import html
import json
from pathlib import Path

from .aggregate import aggregate

CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--mut:#6b6b66;--line:#e2e1dc;--card:#fff;--acc:#2f5d8a;--warn:#a4441c;--ok:#2e7d4f}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#a09f98;--line:#33332f;--card:#1f1f1d;--acc:#7fb0e0;--warn:#e8875f;--ok:#7cc79a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:32px 0 8px}
.mut{color:var(--mut)}.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th{font-weight:600;color:var(--mut);font-size:12px}
td:first-child,th:first-child,td.l,th.l{text-align:left}.warn{color:var(--warn)}.ok{color:var(--ok)}
ul.cav{margin:0;padding-left:18px}ul.cav li{margin:2px 0}svg text{fill:var(--fg);font-size:11px}
svg .ax{stroke:var(--mut);stroke-width:1}svg .gd{stroke:var(--mut);stroke-dasharray:4 4;stroke-width:1;opacity:.6}
.small{font-size:12px}
"""

PALETTE = ["#2f5d8a", "#c2611f", "#3d8b5a", "#8a3f8f", "#b0912a", "#4a8fa3", "#9b3b3b", "#5e6b2f"]


def _f(x, pct=False, nd=1):
    if x is None:
        return "—"
    return f"{x * 100:.{nd}f}%" if pct else f"{x:,.{nd}f}"


def _pareto_svg(points: list[dict], xkey: str, title: str, xlabel: str) -> str:
    pts = [p for p in points if p.get(xkey) is not None and p.get("y") is not None]
    if not pts:
        return f"<p class='mut small'>{html.escape(title)}: no data yet.</p>"
    W, H, ml, mb, mt, mr = 520, 300, 56, 40, 24, 16
    xs, ys = [p[xkey] for p in pts], [p["y"] for p in pts]
    x0, x1 = 0, max(xs) * 1.1 or 1
    y0, y1 = 0, max(ys) * 1.15 or 0.01
    sx = lambda v: ml + (v - x0) / (x1 - x0) * (W - ml - mr)
    sy = lambda v: H - mb - (v - y0) / (y1 - y0) * (H - mb - mt)
    # frontier: lower-left is better on both axes
    front, best = [], float("inf")
    for p in sorted(pts, key=lambda p: (p[xkey], p["y"])):
        if p["y"] < best:
            front.append(p)
            best = p["y"]
    g = [f"<svg viewBox='0 0 {W} {H}' width='100%' role='img' aria-label='{html.escape(title)}'>",
         f"<text x='{ml}' y='14' font-weight='600'>{html.escape(title)}</text>",
         f"<line class='ax' x1='{ml}' y1='{H-mb}' x2='{W-mr}' y2='{H-mb}'/>",
         f"<line class='ax' x1='{ml}' y1='{mt}' x2='{ml}' y2='{H-mb}'/>",
         f"<text x='{(W+ml)/2}' y='{H-8}' text-anchor='middle'>{html.escape(xlabel)}</text>",
         f"<text x='14' y='{(H-mb+mt)/2}' transform='rotate(-90 14 {(H-mb+mt)/2})' text-anchor='middle'>pooled WER</text>"]
    for i in range(5):
        xv, yv = x0 + (x1 - x0) * i / 4, y0 + (y1 - y0) * i / 4
        g.append(f"<text x='{sx(xv)}' y='{H-mb+14}' text-anchor='middle' class='small'>{xv:,.0f}</text>")
        g.append(f"<text x='{ml-6}' y='{sy(yv)+4}' text-anchor='end' class='small'>{yv*100:.1f}%</text>")
    for p in front:   # perpendicular guides from frontier points
        g.append(f"<line class='gd' x1='{sx(p[xkey])}' y1='{sy(p['y'])}' x2='{sx(p[xkey])}' y2='{H-mb}'/>")
        g.append(f"<line class='gd' x1='{ml}' y1='{sy(p['y'])}' x2='{sx(p[xkey])}' y2='{sy(p['y'])}'/>")
    for p in pts:
        c = p["color"]
        g.append(f"<circle cx='{sx(p[xkey])}' cy='{sy(p['y'])}' r='5' fill='{c}'/>")
        g.append(f"<text x='{sx(p[xkey])+8}' y='{sy(p['y'])-6}' class='small'>{html.escape(p['label'])}</text>")
    g.append("</svg>")
    names = ", ".join(html.escape(p["label"]) for p in front)
    return "".join(g) + f"<p class='small mut'>Frontier: {names}</p>"


def _tail_svg(rows: list[dict]) -> str:
    rs = [r for r in rows if r["latency"]["p50"] is not None]
    if not rs:
        return ""
    W, rowh, ml = 760, 22, 300
    H = 30 + rowh * len(rs)
    mx = max(r["latency"]["p99"] or r["latency"]["p50"] for r in rs) * 1.1
    sx = lambda v: ml + v / mx * (W - ml - 20)
    g = [f"<svg viewBox='0 0 {W} {H}' width='100%' role='img' aria-label='tail latency'>",
         "<text x='0' y='14' font-weight='600'>Tail latency: P50 → P99 bar, notch at P95</text>"]
    for i, r in enumerate(rs):
        y = 28 + i * rowh
        la = r["latency"]
        p50, p95, p99 = la["p50"], la["p95"] or la["p50"], la["p99"] or la["p50"]
        warn = p99 > 3 * p50
        col = "var(--warn)" if warn else "var(--acc)"
        g.append(f"<text x='0' y='{y+11}' class='small'>{html.escape(r['label'])}</text>")
        g.append(f"<rect x='{sx(p50)}' y='{y+2}' width='{max(1, sx(p99)-sx(p50))}' height='10' fill='{col}' opacity='.35'/>")
        g.append(f"<line x1='{sx(p95)}' x2='{sx(p95)}' y1='{y}' y2='{y+14}' stroke='{col}' stroke-width='2'/>")
        g.append(f"<text x='{sx(p99)+4}' y='{y+11}' class='small'>{p50:,.0f} / {p95:,.0f} / {p99:,.0f} ms{' ⚠ P99>3×P50' if warn else ''}</text>")
    g.append("</svg>")
    return "".join(g)


def caveats(agg: dict) -> list[str]:
    run, rows = agg["run"], agg["rows"]
    c = []
    hosts = {r["hosting"] for r in rows}
    if len(hosts) > 1:
        c.append("Hosted and self-hosted/local models are not comparable on latency: network and "
                 "hardware differ. They are flagged in the Hosting column.")
    if "public" in run["split"]:
        c.append("Public dataset: models may have trained on it (contamination risk).")
    if "gemini" in run["reference_origin"]:
        c.append("References were generated by Gemini, not human-verified. Rankings within the "
                 "reference error rate are not meaningful; hand-check a sample before publishing.")
    if any(r["latency"]["n"] < 1000 for r in rows if r["latency"]["n"]):
        c.append("P99 from fewer than 1,000 samples is an estimate of the tail, not a measurement "
                 "of it (n is shown beside every percentile).")
    c.append("Latency percentiles are conditional on completion; read them with the completion "
             "rate beside them. Failures above 1% are flagged.")
    c.append("Results assume known utterance boundaries (labelled final VAD stop) and do not "
             "measure turn-taking or endpointing quality.")
    if any(r["semantic_n"] for r in rows):
        c.append("Semantic WER comes from an LLM judge; judge agreement with humans is not yet "
                 "measured unless a calibrate-judge result is listed.")
    else:
        c.append("Semantic WER not computed in this score (plain WER only).")
    n_retry = sum(r.get("retried", 0) for r in rows)
    if n_retry:
        c.append(f"{n_retry} failed sessions were re-sent after the run (retry-failed), one at a "
                 "time. Completion, WER and cost use each session's latest attempt; first-try "
                 "completion is shown beside it as the reliability number. Retries above "
                 "concurrency 1 ran without load and are excluded from latency.")
    v = run.get("validity") or {}
    if any(r.get("lang", "en") != "en" for r in rows):
        c.append("Plain WER for non-English rows uses Dograh's ml-1 normalizer (numbers to words "
                 "per language, decimal comma, compounds merged). 'OLB WER' re-scores the same "
                 "transcripts the way the Open ASR Leaderboard does, only to compare with "
                 "published numbers; it over-counts number formatting differences.")
        c.append("Models trained on NVIDIA Granary (Parakeet v3, Canary v2) saw pseudo-labelled "
                 "VoxPopuli/YODAS audio; prefer FLEURS for cross-model claims.")
    for u in v.get("unsupported") or []:
        c.append(f"N/A: {u['model']} does not support '{u['lang']}' ({u['samples']} samples not run).")
    if v and not v.get("valid", True):
        c.append("RUN INVALID: event-loop lag or a row-count check failed; see validity.")
    att = agg.get("attribution")
    if att is not None and not att["summary"]["valid"]:
        c.append("RUN INVALID (failure attribution): " + "; ".join(att["summary"]["reasons"])
                 + ". See 'Failures and who caused them'.")
    if att is not None:
        c.append("Rank on penalized WER: plain pooled WER ignores failed sessions, so a vendor "
                 "that fails on hard clips looks more accurate than it is.")
    if run["instance"].get("os", "").lower().startswith("windows"):
        c.append("Run on a Windows development machine: numbers are for harness validation only.")
    return c


def write_report(db: Path, run_id: str, score_id: str | None = None, out: Path | None = None) -> Path:
    agg = aggregate(db, run_id, score_id)
    out = out or Path(db).parent / f"report-{run_id}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "aggregate.json").write_text(json.dumps(agg, indent=2, sort_keys=True), encoding="utf-8")
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "mode", "condition", "level", "attempted", "completion", "pooled_wer",
                    "wer_lo", "wer_hi", "mean_wer", "perfect", "semantic_wer", "lat_metric",
                    "p50", "p90", "p95", "p99", "n_lat", "cost_per_1k_min",
                    "first_try_completion", "retried", "lang", "region", "olb_wer", "cer",
                    "penalized_wer"])
        for r in agg["rows"]:
            la = r["latency"]
            w.writerow([r["model"], r["mode"], r["condition"], r["level"], r["attempted"], r["completion"],
                        r["pooled_wer"], *r["pooled_wer_ci"], r["mean_wer"], r["perfect"], r["semantic_wer"],
                        r["latency_metric"], la["p50"], la["p90"], la["p95"], la["p99"], la["n"],
                        r["cost_per_1k_min"], r["first_try_completion"], r["retried"],
                        r.get("lang"), r.get("region"), r.get("olb_wer"), r.get("cer"),
                        r.get("penalized_wer")])
    (out / "index.html").write_text(render(agg), encoding="utf-8")
    return out / "index.html"


def _lang_matrix(rows: list[dict], unsupported: list[dict]) -> str:
    """Language x model tables (pooled WER, P95), at the lowest level, one per condition."""
    e = html.escape
    langs = sorted({r["lang"] for r in rows} | {u["lang"] for u in unsupported})
    models = sorted({r["model"] for r in rows})
    na = {(u["model"], u["lang"]) for u in unsupported}
    out = ["<h2>Language × model</h2>"]
    for cond in sorted({r["condition"] for r in rows}):
        lv = min(r["level"] for r in rows if r["condition"] == cond)
        cell = {(r["model"], r["lang"]): r for r in rows if r["condition"] == cond and r["level"] == lv}
        out.append(f"<div class='card scroll'><b>{e(cond)} · concurrency {lv:g}</b> "
                   "<span class='small mut'>pooled WER (ml-1) · P95 ms</span><table><thead><tr><th>Model</th>"
                   + "".join(f"<th>{e(l)}</th>" for l in langs) + "</tr></thead><tbody>")
        for m in models:
            tds = []
            for l in langs:
                r = cell.get((m, l))
                if r is not None:
                    tds.append(f"<td>{_f(r['pooled_wer'], True, 2)} · {_f(r['latency']['p95'], nd=0)}</td>")
                else:
                    tds.append(f"<td class='mut'>{'N/A' if (m, l) in na else '—'}</td>")
            out.append(f"<tr><td>{e(m)}</td>{''.join(tds)}</tr>")
        out.append("</tbody></table></div>")
    return "".join(out)


def render(agg: dict) -> str:
    run, rows = agg["run"], agg["rows"]
    models = sorted({r["model"] for r in rows})
    color = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(models)}
    ml = any(r.get("lang", "en") != "en" for r in rows)
    for r in rows:
        r["label"] = (f"{r['model']} · {r['lang']} · {r['condition']} · c{r['level']:g}" if ml
                      else f"{r['model']} · {r['condition']} · c{r['level']:g}")
    v = dict(run.get("validity") or {})
    att = agg.get("attribution")
    if att is not None and not att["summary"]["valid"]:
        v["valid"] = False                      # shown INVALID; the stored row is untouched
    lv = v.get("levels", [])
    lag = max((l["loop_lag_p99_ms"] for l in lv), default=None)
    def _net(d):
        own = ", ".join(f"{a} {b}" for a, b in d.items() if a.endswith("_ms"))
        also = [f"{urlparse(x.get('url', '')).hostname} {x.get('tls_connect_ms', x.get('connect_ms', 'err'))}"
                for x in d.get("also") or []]
        return own + (f" (vs {', '.join(also)})" if also else "")
    net = "; ".join(f"{k}: {_net(d)}" for k, d in (run["network"] or {}).items())
    e = html.escape
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
             f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>ASR Bench Report</title><style>{CSS}</style></head><body><main>",
             f"<h1>ASR benchmark — {e(run['run_id'])}</h1>",
             f"<p class='mut'>{e(run['created_utc'][:19])} UTC · dataset {e(run['dataset'])} "
             f"(hash {e(run['dataset_hash'][:12])}, n={run['n_samples']}, reviewed {_f(run['reviewed_frac'], True, 0)}) · "
             f"score {e(str(run['score_id']))}</p>",
             "<div class='grid'>",
             f"<div class='card'><b>Instance</b><br><span class='small'>{e(run['instance'].get('os',''))}<br>"
             f"{run['instance'].get('cpus')} CPUs · {run['instance'].get('mem_gb')} GB · Python {e(run['instance'].get('python',''))}</span></div>",
             f"<div class='card'><b>Validity</b><br><span class='small {'ok' if v.get('valid') else 'warn'}'>"
             f"{'valid' if v.get('valid') else 'INVALID or unknown'}</span><br><span class='small'>max loop-lag P99 "
             f"{_f(lag, nd=2)} ms · stop_secs {run['stop_secs']}</span></div>",
             f"<div class='card'><b>Network baseline</b><br><span class='small'>{e(net) or '—'}</span></div>",
             f"<div class='card'><b>Clock</b><br><span class='small'>{e(run['clock'].get('implementation',''))}, "
             f"resolution {run['clock'].get('resolution_s')} s</span></div></div>",
             "<h2>Caveats</h2><div class='card'><ul class='cav'>",
             *[f"<li>{e(c)}</li>" for c in caveats(agg)], "</ul></div>",
             "<h2>Main table</h2><div class='card scroll'><table><thead><tr>"
             "<th>Model</th>" + ("<th class='l'>Lang</th><th class='l'>Region</th>" if ml else "") +
             "<th class='l'>Hosting</th><th class='l'>Mode</th><th class='l'>Cond.</th><th>Level</th>"
             "<th>Completion</th><th>Perfect</th><th>Pooled WER [95% CI]</th>" + ("<th>OLB WER</th><th>CER</th>" if ml else "") +
             "<th>Mean WER</th><th>Sem. WER</th>"
             "<th class='l'>Latency</th><th>P50</th><th>P95 [CI]</th><th>P99 [CI]</th><th>n</th><th>Fin.-ack P50</th>"
             "<th>Cold</th><th>$/1k min</th></tr></thead><tbody>"]
    for r in rows:
        la, sec = r["latency"], r["latency_secondary"]
        fail = 1 - (r["completion"] or 0)
        ci = lambda c: f" <span class='mut small'>[{_f(c[0], nd=0)}–{_f(c[1], nd=0)}]</span>" if c else ""
        p99w = " <span class='warn small'>low n</span>" if la["n"] and la["n"] < 1000 else ""
        failw = f" <span class='warn small'>{_f(fail, True)} fail</span>" if fail > 0.01 else ""
        if r.get("retried"):
            failw += (f" <span class='warn small'>first try {_f(r['first_try_completion'], True)};"
                      f" {r['recovered']}/{r['retried']} recovered on retry</span>")
        parts.append(
            f"<tr><td>{e(r['model'])}</td>"
            + (f"<td class='l'>{e(r['lang'])}</td><td class='l'>{e(str(r.get('region') or '—'))}</td>" if ml else "")
            + f"<td class='l'>{e(r['hosting'])}</td><td class='l'>{e(r['mode'])}</td>"
            f"<td class='l'>{e(r['condition'])}</td><td>{r['level']:g}</td>"
            f"<td>{_f(r['completion'], True)}{failw}</td><td>{_f(r['perfect'], True)}</td>"
            f"<td>{_f(r['pooled_wer'], True, 2)} <span class='mut small'>[{_f(r['pooled_wer_ci'][0], True, 2)}–{_f(r['pooled_wer_ci'][1], True, 2)}]</span>"
            + (f"<br><span class='small'>penalized <b>{_f(r['penalized_wer'], True, 2)}</b></span>"
               if "penalized_wer" in r else "") + "</td>"
            + (f"<td>{_f(r.get('olb_wer'), True, 2)}</td><td>{_f(r.get('cer'), True, 2)}</td>" if ml else "")
            +
            f"<td>{_f(r['mean_wer'], True, 2)}</td><td>{_f(r['semantic_wer'], True, 2)}</td>"
            f"<td class='l small'>{e(r['latency_metric'])}</td><td>{_f(la['p50'], nd=0)}</td>"
            f"<td>{_f(la['p95'], nd=0)}{ci(la.get('p95_ci'))}</td><td>{_f(la['p99'], nd=0)}{ci(la.get('p99_ci'))}{p99w}</td>"
            f"<td>{la['n']}</td><td>{_f((sec.get('finalize_ack_ms') or {}).get('p50'), nd=0)}</td>"
            f"<td>{_f(r['cold_ms'], nd=0)}</td><td>{_f(r['cost_per_1k_min'], nd=2)}</td></tr>")
    parts.append("</tbody></table><p class='small mut'>Latency in ms. Streaming: TTFS = last final segment − speech end "
                 "(Pipecat definition). Batch: utterance latency = response complete − speech end, which includes the "
                 f"{run['stop_secs']} s VAD stop wait. Percentiles over completed sustain-phase sessions.</p></div>")
    if ml:
        parts.append(_lang_matrix(rows, (run.get("validity") or {}).get("unsupported") or []))
    pts50 = [{"label": r["label"], "x50": r["latency"]["p50"], "x95": r["latency"]["p95"],
              "y": r["pooled_wer"], "color": color[r["model"]]} for r in rows]
    parts += ["<h2>Accuracy vs latency</h2><div class='grid' style='grid-template-columns:repeat(auto-fit,minmax(360px,1fr))'>",
              f"<div class='card'>{_pareto_svg(pts50, 'x50', 'P50 latency vs pooled WER', 'P50 latency (ms)')}</div>",
              f"<div class='card'>{_pareto_svg(pts50, 'x95', 'P95 latency vs pooled WER', 'P95 latency (ms)')}</div></div>",
              f"<h2>Tail latency</h2><div class='card scroll'>{_tail_svg(rows)}</div>"]
    if agg.get("phone_line"):
        parts.append(_phone_line_html(agg["phone_line"], ml))
    if agg["comparisons"]:
        parts.append("<h2>Paired comparisons</h2><div class='card scroll'><table><thead><tr>"
                     + ("<th class='l'>Lang</th>" if ml else "") + "<th class='l'>Cond.</th>"
                     "<th>Level</th><th class='l'>A</th><th class='l'>B</th><th>n</th><th>WER A−B [95% CI]</th>"
                     "<th class='l'>Verdict</th><th>P95 A−B ms [CI]</th><th class='l'>Verdict</th></tr></thead><tbody>")
        for c in agg["comparisons"]:
            d, p = c["pooled_wer_diff"], c["p95_ms_diff"]
            parts.append(
                "<tr>" + (f"<td class='l'>{e(c.get('lang', ''))}</td>" if ml else "")
                + f"<td class='l'>{e(c['condition'])}</td><td>{c['level']:g}</td><td class='l'>{e(c['a'])}</td>"
                f"<td class='l'>{e(c['b'])}</td><td>{c['n_paired']}</td>"
                f"<td>{_f(d['diff'], True, 2)} [{_f(d['lo'], True, 2)}, {_f(d['hi'], True, 2)}]</td>"
                f"<td class='l'>{e(d['verdict'])}</td>"
                f"<td>{'—' if not p else f'{_f(p['diff'], nd=0)} [{_f(p['lo'], nd=0)}, {_f(p['hi'], nd=0)}]'}</td>"
                f"<td class='l'>{'n<20' if not p else e(p['verdict'])}</td></tr>")
        parts.append("</tbody></table><p class='small mut'>Paired bootstrap over the same sample IDs (1,000 resamples). "
                     "A verdict needs the CI of the difference to exclude zero.</p></div>")
    parts.append("<h2>Slices</h2><div class='card scroll'><table><thead><tr><th>Model · condition · level</th>")
    buckets = list(rows[0]["slices"]) if rows else []
    parts += [f"<th>{e(b)} WER</th><th>{e(b)} P50</th><th>{e(b)} n</th>" for b in buckets]
    parts.append("</tr></thead><tbody>")
    for r in rows:
        parts.append(f"<tr><td>{e(r['label'])}</td>" + "".join(
            f"<td>{_f(r['slices'][b]['pooled_wer'], True, 2)}</td><td>{_f(r['slices'][b]['p50_ms'], nd=0)}</td><td>{r['slices'][b]['n']}</td>"
            for b in buckets) + "</tr>")
    parts.append("</tbody></table></div>")
    parts.append("<h2>Failures and diagnostics</h2><div class='card scroll'><table><thead><tr><th>Model · condition · level</th>"
                 "<th class='l'>Status counts</th><th>S / D / I</th><th>VAD detect lag P50</th><th>From finalize P50</th>"
                 "<th>Pacing slip P99 max</th></tr></thead><tbody>")
    for r in rows:
        sec = r["latency_secondary"]
        parts.append(f"<tr><td>{e(r['label'])}</td><td class='l small'>{e(json.dumps(r['statuses']))}</td>"
                     f"<td>{r['sub']} / {r['del']} / {r['ins']}</td>"
                     f"<td>{_f((sec.get('vad_detect_lag_ms') or {}).get('p50'), nd=1)}</td>"
                     f"<td>{_f((sec.get('from_finalize_ms') or {}).get('p50'), nd=1)}</td>"
                     f"<td>{_f(r['slip_p99_max_ms'], nd=2)}</td></tr>")
    parts.append("</tbody></table></div>")
    parts.append(_attribution_html(agg))
    parts.append("</main></body></html>")
    return "".join(parts)


def _attribution_html(agg: dict) -> str:
    e = html.escape
    att = agg.get("attribution")
    head = "<h2>Failures and who caused them</h2>"
    if att is None:
        return (head + "<div class='card'><p class='small mut'>Not available: this run was recorded "
                "before failure attribution (no vendor evidence, network samples or control "
                "vendor). Failed sessions are excluded from WER, as the status counts above "
                "show.</p></div>")
    s = att["summary"]
    c = s["constants"]
    ctrl = s["control"]
    net = s.get("network") or {}
    verdict = ("<span class='ok'>attribution valid</span>" if s["valid"] else
               "<span class='warn'>RUN INVALID: " + e("; ".join(s["reasons"])) + "</span>")
    out = [head, "<div class='card'>",
           f"<p>{verdict} · {s['failed']} of {s['sessions']} ranked sessions failed: "
           + ", ".join(f"{k} {v}" for k, v in s["by_label"].items())
           + f" · unknown {_f(s['unknown_frac'], True, 2)} · control vendor "
           f"{ctrl['failed']}/{ctrl['sessions']} failed"
           + (f" ({_f(ctrl['fail_rate'], True, 1)})" if ctrl["fail_rate"] is not None else "")
           + f" · neutral host median {_f(net.get('neutral_median_ms'), nd=1)} ms, "
           f"{net.get('neutral_degraded', 0)}/{net.get('neutral_samples', 0)} samples degraded</p>",
           *[f"<p class='small warn'>{e(n)}</p>" for n in s.get("notes", [])],
           "<p class='small mut'>Labels: <b>vendor</b> (vendor error/HTTP status, or a timeout "
           "while other models answered, with the control vendor and the neutral host healthy); "
           "<b>harness_or_network</b> (our VAD missed the stop, or the control vendor failed, the "
           f"event loop lagged &gt; {c['loop_lag_flag_ms']:g} ms, or the neutral host degraded "
           f"within ±{c['window_s']:g} s); <b>bad_clip</b> (every model failed this sample); "
           "<b>unknown</b> (not enough evidence). Penalized WER counts a vendor failure as 100% "
           "error and drops harness, bad-clip and unknown samples for every model, so all models "
           f"are scored on the same samples. Run invalid above {c['unknown_max_frac']:.0%} "
           f"unknown or {c['control_fail_max_frac']:.0%} control failures.</p></div>",
           "<div class='card scroll' style='margin-top:8px'><table><thead><tr>"
           "<th>Model · condition · level</th><th>Attempted</th><th>First-try</th>"
           "<th>Completion</th><th>Pooled WER</th><th>Penalized WER</th><th>Kept</th>"
           "<th>Penalized</th><th>Dropped (all)</th><th>vendor</th><th>harness/net</th>"
           "<th>bad clip</th><th>unknown</th></tr></thead><tbody>"]
    for m in att["models"]:
        lab = m["labels_all_attempts"]
        out.append(
            f"<tr><td>{e(m['model'])}{' · ' + e(m['lang']) if m.get('lang') not in (None, 'en') else ''}"
            f" · {e(m['condition'])} · c{m['level']:g}</td>"
            f"<td>{m['attempted']}</td><td>{_f(m['first_try_completion'], True)}</td>"
            f"<td>{_f(m['completion'], True)}</td><td>{_f(m['pooled_wer'], True, 2)}</td>"
            f"<td><b>{_f(m.get('penalized_wer'), True, 2)}</b></td><td>{m.get('kept', 0)}</td>"
            f"<td>{m.get('penalized', 0)}</td><td>{m.get('dropped_all_models', 0)}</td>"
            f"<td>{lab['vendor']}</td><td>{lab['harness_or_network']}</td>"
            f"<td>{lab['bad_clip']}</td><td>{lab['unknown']}</td></tr>")
    out.append("</tbody></table><p class='small mut'>Label counts include every attempt "
               "(retries too); penalized WER uses each session's latest attempt.</p></div>")
    if att["penalized_comparisons"]:
        out.append("<div class='card scroll' style='margin-top:8px'><table><thead><tr>"
                   "<th class='l'>Cond.</th><th>Level</th><th class='l'>A</th><th class='l'>B</th>"
                   "<th>n</th><th>Penalized WER A−B [95% CI]</th><th class='l'>Verdict</th>"
                   "</tr></thead><tbody>")
        for p in att["penalized_comparisons"]:
            d = p["penalized_wer_diff"]
            out.append(f"<tr><td class='l'>{e(p['condition'])}"
                       f"{' · ' + e(p['lang']) if p.get('lang') not in (None, '', 'en') else ''}</td>"
                       f"<td>{p['level']:g}</td>"
                       f"<td class='l'>{e(p['a'])}</td><td class='l'>{e(p['b'])}</td>"
                       f"<td>{p['n_paired']}</td><td>{_f(d['diff'], True, 2)} "
                       f"[{_f(d['lo'], True, 2)}, {_f(d['hi'], True, 2)}]</td>"
                       f"<td class='l'>{e(d['verdict'])}</td></tr>")
        out.append("</tbody></table></div>")
    if att["failures"]:
        out.append("<div class='card scroll' style='margin-top:8px'><table><thead><tr>"
                   "<th class='l'>Model</th><th class='l'>Sample</th><th class='l'>Cond.</th>"
                   "<th>Level</th><th>Try</th><th class='l'>Status</th><th class='l'>Label</th>"
                   "<th class='l'>Rule</th><th>HTTP</th><th>WS close</th>"
                   "<th class='l'>Request id</th><th class='l'>Error</th></tr></thead><tbody>")
        for f in att["failures"]:
            out.append(
                f"<tr><td class='l'>{e(f['model'])}{' (control)' if f['control'] else ''}</td>"
                f"<td class='l small'>{e(f['sample_id'][:12])}</td><td class='l'>{e(f['condition'])}</td>"
                f"<td>{f['level']:g}</td><td>{f['attempt']}</td><td class='l'>{e(f['status'])}</td>"
                f"<td class='l'>{e(f['label'])}</td><td class='l small'>{e(f['rule'])}</td>"
                f"<td>{'—' if f['http_status'] is None else f['http_status']}</td>"
                f"<td>{'—' if f['ws_close_code'] is None else f['ws_close_code']}</td>"
                f"<td class='l small'>{e(str(f['request_id'] or '—'))}</td>"
                f"<td class='l small'>{e(f['error'])}</td></tr>")
        more = att["n_failures"] - len(att["failures"])
        out.append("</tbody></table>" + (f"<p class='small mut'>{more} more not shown; "
                                         "see failure_attribution in SQLite.</p>" if more > 0 else "")
                   + "</div>")
    return "".join(out)


def _phone_line_html(pl: list[dict], ml: bool) -> str:
    """Clean audio vs the simulated phone line, per model (and language)."""
    e = html.escape
    def verdict(d):
        if not d:
            return "—"
        return {"A lower": "better on phone", "B lower": "worse on phone"}.get(d["verdict"], "no clear difference")

    def ci(d, pct, nd):
        if not d or d.get("diff") is None:
            return "—"
        return f"{_f(d['diff'], pct, nd)} [{_f(d['lo'], pct, nd)}, {_f(d['hi'], pct, nd)}]"
    out = ["<h2>Clean audio vs phone line</h2><div class='card scroll'><table><thead><tr>"
           "<th class='l'>Model</th>" + ("<th class='l'>Lang</th>" if ml else "")
           + "<th class='l'>Phone condition</th><th>Level</th><th>n</th><th>WER clean</th><th>WER phone</th>"
           "<th>WER change [95% CI]</th><th class='l'>Verdict</th><th>Semantic WER change [CI]</th>"
           "<th>P50 latency change ms [CI]</th></tr></thead><tbody>"]
    for r in pl:
        out.append("<tr>" f"<td class='l'>{e(r['model'])}</td>"
                   + (f"<td class='l'>{e(r['lang'])}</td>" if ml else "")
                   + f"<td class='l'>{e(r['condition'])}</td><td>{r['level']:g}</td><td>{r['n_paired']}</td>"
                   f"<td>{_f(r['clean_wer'], True, 2)}</td><td>{_f(r['phone_wer'], True, 2)}</td>"
                   f"<td>{ci(r['wer_diff'], True, 2)}</td><td class='l'>{verdict(r['wer_diff'])}</td>"
                   f"<td>{ci(r['semantic_wer_diff'], True, 2)}</td>"
                   f"<td>{ci(r['p50_ms_diff'], False, 0) if r['p50_ms_diff'] else 'n<20'}</td></tr>")
    out.append("</tbody></table><p class='small mut'>Change = phone line minus clean audio, paired on the same "
               "samples that completed in both (bootstrap, 1,000 resamples). A verdict needs the CI to exclude zero."
               "</p></div>")
    return "".join(out)
