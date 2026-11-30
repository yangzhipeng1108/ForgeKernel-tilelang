"""Knowledge on/off paired A/B: does the knowledge base actually help? (InferRSI I1)

ForgeKernel ships a knowledge base (``hw_kb/``) and trusts it helps. A/B turns that trust into
something measurable: run the same tasks in two arms -- **on** (the KB corpus is delivered) and
**off** (it is not) -- under the same budget/protocol, and compare the paired outcomes. This module
is the **statistics** only (no GPU, no agent): given per-task on/off pairs it reports the paired
log-ratio medians and a direction, and it is deliberately **descriptive** -- a comparison over the
declared tasks/budget, never a significance test and never a "knowledge is generally effective"
claim.

Discipline (from InferRSI's benchmark comparison):

* A pair with a missing or invalid side **stays in the denominator** -- dropping it would bias the
  median toward the tasks that happened to measure. Too few valid pairs ⇒ ``insufficient``.
* Direction is decided against a **frozen neutral band** (in log-ratio units), not a p-value:
  ``improvement`` / ``no-gain`` / ``regression`` / ``tradeoff`` (one metric up, another down) /
  ``insufficient`` (not enough valid pairs).
* Tokens/wall are displayed separately; they never silently feed the speedup verdict.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field


INSUFFICIENT = "insufficient"
IMPROVEMENT = "improvement"
NO_GAIN = "no-gain"
REGRESSION = "regression"
TRADEOFF = "tradeoff"

# The metrics a pair can carry. "speedup" is the optimization basis; the other two are cost facts
# shown separately (never folded into the speedup ratio).
SPEEDUP = "speedup"
WALL = "wall_seconds"
TOKENS = "tokens"


@dataclass(frozen=True)
class Pair:
    """One task measured in both arms. ``on`` is with the KB delivered, ``off`` without.

    A side is valid for a metric only when the value is a finite positive number; a missing/zero/
    negative value makes that side invalid **for that metric** (the pair still counts toward the
    denominator, per the discipline above). Higher ``speedup`` is better; lower ``wall_seconds`` /
    ``tokens`` is better -- the sign is normalised so a positive log-ratio always means "on better".
    """

    task: str
    on_speedup: float | None = None
    off_speedup: float | None = None
    on_wall_seconds: float | None = None
    off_wall_seconds: float | None = None
    on_tokens: float | None = None
    off_tokens: float | None = None


def _valid(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def _log_ratio(metric: str, on, off) -> float | None:
    """log(on/off) for a larger-is-better metric, log(off/on) for a smaller-is-better one.

    Positive always means "the on arm is better". None when either side is invalid."""
    if not (_valid(on) and _valid(off)):
        return None
    if metric == SPEEDUP:
        return math.log(on / off)
    # wall / tokens: smaller is better, so on better => off/on > 1
    return math.log(off / on)


def _ratio(metric: str, on, off) -> float | None:
    if not (_valid(on) and _valid(off)):
        return None
    return on / off if metric == SPEEDUP else off / on


_METRIC_FIELDS = {
    SPEEDUP: ("on_speedup", "off_speedup"),
    WALL: ("on_wall_seconds", "off_wall_seconds"),
    TOKENS: ("on_tokens", "off_tokens"),
}


def _metric_stats(pairs, metric: str) -> dict:
    logs = []
    ratios = []
    for p in pairs:
        on_f, off_f = _METRIC_FIELDS[metric]
        on, off = getattr(p, on_f), getattr(p, off_f)
        lr = _log_ratio(metric, on, off)
        if lr is not None:
            logs.append(lr)
            ratios.append(_ratio(metric, on, off))
    return {"metric": metric, "valid": len(logs), "total": len(pairs),
            "log_ratios": logs, "ratios": ratios}


def _direction(median_log: float | None, neutral_log: float, valid: int, minimum: int) -> str:
    if valid < minimum or median_log is None:
        return INSUFFICIENT
    if median_log > neutral_log:
        return IMPROVEMENT
    if median_log < -neutral_log:
        return REGRESSION
    return NO_GAIN


def compare_knowledge(pairs, *, neutral_band: float = 0.0, minimum_pairs: int = 1,
                      metrics=(SPEEDUP, WALL, TOKENS)) -> dict:
    """The knowledge A/B report for the paired tasks (descriptive, not a significance test).

    ``neutral_band``: a positive speedup/ratio change smaller than this (in log-ratio units) reads
    as ``no-gain`` -- a frozen relative neutral band, not a test. ``minimum_pairs``: fewer valid
    pairs than this on the speedup basis ⇒ the overall direction is ``insufficient``.

    Returns ``{"tasks": [per-task...], "by_metric": {metric: {valid,total,median_ratio,...}},
    "speedup_direction": str, "cost_directions": {metric: direction}|None, "conclusive": bool,
    "note": str}``. The **overall direction uses the speedup basis only**; a cost metric that moves
    the other way downgrades the verdict to ``tradeoff`` (a documented, not hidden, trade).
    """
    neutral_log = math.log1p(neutral_band) if neutral_band > 0 else 0.0
    by_metric: dict[str, dict] = {}
    for m in metrics:
        s = _metric_stats(pairs, m)
        med_log = statistics.median(s["log_ratios"]) if s["log_ratios"] else None
        med_ratio = (math.exp(med_log) if med_log is not None else None)
        s2 = {"metric": m, "valid": s["valid"], "total": s["total"],
              "median_log_ratio": med_log,
              "median_ratio": med_ratio,
              "direction": _direction(med_log, neutral_log, s["valid"], minimum_pairs)}
        by_metric[m] = s2
    speed = by_metric.get(SPEEDUP, {"direction": INSUFFICIENT, "valid": 0, "total": len(pairs)})
    overall = speed["direction"]
    # A cost metric that regressed/gained opposite to speedup makes the pair a tradeoff, shown.
    cost_dirs = {}
    for m in (WALL, TOKENS):
        if m in by_metric and by_metric[m]["valid"]:
            cost_dirs[m] = by_metric[m]["direction"]
    if overall == IMPROVEMENT and any(d == REGRESSION for d in cost_dirs.values()):
        overall = TRADEOFF
    conclusive = overall != INSUFFICIENT
    return {
        "tasks": [{"task": p.task,
                   "speedup_on": p.on_speedup, "speedup_off": p.off_speedup,
                   "speedup_ratio": _ratio(SPEEDUP, p.on_speedup, p.off_speedup)}
                  for p in pairs],
        "by_metric": by_metric,
        "speedup_direction": speed["direction"],
        "overall_direction": overall,
        "cost_directions": cost_dirs or None,
        "conclusive": conclusive,
        "note": ("descriptive comparison over the declared tasks and budget; not a statistical "
                 "significance test and not a general claim about knowledge efficacy"),
    }


def render_knowledge_ab(report: dict) -> str:
    """A one-block digest: per-metric median ratio, valid/total pairs, overall direction."""
    lines = [f"knowledge A/B: {report['overall_direction'].upper()} "
             f"(speedup basis: {report['speedup_direction']})"]
    for m, s in report["by_metric"].items():
        med = ("—" if s["median_ratio"] is None else f"{s['median_ratio']:.3f}x")
        lines.append(f"  {m:12} on/off median {med:>9}  [{s['valid']}/{s['total']} pairs] "
                     f"{s['direction']}")
    if report.get("cost_directions"):
        lines.append(f"  cost trade: {report['cost_directions']}")
    lines.append(f"  note: {report['note']}")
    return "\n".join(lines)
