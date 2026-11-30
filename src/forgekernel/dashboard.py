"""Offline single-file HTML dashboard with a JSON digest (InferRSI I7)

Turn a run's facts into one self-contained ``.html`` a reviewer can open with no server, plus a
JSON digest that ties the human-readable page to the exact facts it renders (so the page and the
digest cannot silently drift). Pure string templating -- no web deps, no filesystem.

The page shows: the verdict line, a baseline-vs-candidate metric table, and the per-round trace
(round, best speedup, verdict), each anchored by ``id`` so the JSON digest can link to a section.
"""

from __future__ import annotations

import hashlib
import html
import json


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def _esc(x) -> str:
    return html.escape("" if x is None else str(x))


def render_dashboard(run: dict) -> tuple[str, dict]:
    """Return ``(html, digest)`` for a run dict.

    Expected ``run`` shape (all optional; missing fields render as em-dash):
    ``{"task", "verdict", "metrics": {name: {baseline, candidate, ratio}},
       "rounds": [{round, best_speedup, verdict}], "gates": {name: bool|None}}``.

    ``digest`` = ``{"html_sha256", "facts_sha256", "sections": {name: anchor}}`` so a reader can
    verify the page matches the facts and jump to a section."""
    task = run.get("task", "run")
    verdict = run.get("verdict", "—")
    metrics = run.get("metrics", {}) or {}
    rounds = run.get("rounds", []) or []
    gates = run.get("gates", {}) or {}

    rows = []
    for name, m in metrics.items():
        base = m.get("baseline")
        cand = m.get("candidate")
        ratio = m.get("ratio")
        rtxt = "—" if ratio is None else f"{ratio:.3f}x"
        rows.append(f"<tr><td>{_esc(name)}</td><td>{_esc(base)}</td>"
                    f"<td>{_esc(cand)}</td><td>{rtxt}</td></tr>")
    metric_table = ("<table id='metrics'><tr><th>metric</th><th>baseline</th>"
                    "<th>candidate</th><th>ratio</th></tr>" + "".join(rows) + "</table>")

    rrows = []
    for r in rounds:
        rrows.append(f"<tr><td>{_esc(r.get('round'))}</td>"
                     f"<td>{_esc(r.get('best_speedup'))}</td>"
                     f"<td>{_esc(r.get('verdict'))}</td></tr>")
    round_table = ("<table id='rounds'><tr><th>round</th><th>best speedup</th>"
                   "<th>verdict</th></tr>" + "".join(rrows) + "</table>")

    gtxt = ", ".join(f"{k}={v}" for k, v in gates.items()) or "—"
    body = f"""<!doctype html><html><head><meta charset="utf-8">
<title>ForgeKernel dashboard — {_esc(task)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:2rem;max-width:60rem}}
table{{border-collapse:collapse;margin:.5rem 0}}td,th{{border:1px solid #ccc;padding:.25rem .6rem}}
code{{background:#f3f3f3;padding:.1rem .3rem}}h1{{font-size:1.3rem}}</style></head><body>
<h1 id="verdict">ForgeKernel run — {_esc(task)}</h1>
<p>verdict: <strong>{_esc(verdict)}</strong> · gates: <code>{_esc(gtxt)}</code></p>
<h2 id="metrics-h">baseline vs candidate</h2>{metric_table}
<h2 id="rounds-h">rounds</h2>{round_table}
<p style="color:#888;font-size:.8rem">offline single-file dashboard</p>
</body></html>"""

    facts = {"task": task, "verdict": verdict, "metrics": metrics, "rounds": rounds,
             "gates": dict(gates)}
    digest = {
        "html_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "facts_sha256": _digest(facts),
        "sections": {"verdict": "verdict", "metrics": "metrics", "rounds": "rounds"},
    }
    return body, digest


def verify_dashboard(body: str, digest: dict) -> bool:
    """Whether the HTML still matches the digest it was rendered with (drift check)."""
    return hashlib.sha256(body.encode("utf-8")).hexdigest() == digest.get("html_sha256")
