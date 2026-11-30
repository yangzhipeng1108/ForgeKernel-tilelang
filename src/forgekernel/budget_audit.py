"""Budget-aware optimization scoring: the Speedup-Token Score (STS) and its accounting rules.

The optimisation loop records *what* each iteration achieved (``IterationRecord.vs_ref*``) but
historically not *what it cost to get there* nor *when* the gain landed. Two runs can reach the
same final speedup while one found it in three iterations and the other in thirty -- and that
difference is exactly what a token/time budget cares about. This module scores a run's trajectory
the way AscendGYM does (arXiv:2611.17621):

    S_k    = L0 / L_best(B_k)            # best speedup after the k-th evaluation
    Δg_k   = log2(S_k) − log2(S_{k−1})
    STS    = 100·log2(S_final) − 50·Σ (B_k/B_max)·Δg_k

The first term rewards the final gain; the second penalises gains obtained late in the token
budget, so for the same final speedup an earlier improvement scores higher.

**Accounting discipline (the part that keeps STS honest).** ``B_k`` is the cumulative token cost
at the moment evaluation k finished, including failed and no-improvement attempts. If any
required checkpoint's cost is unknown, the score is ``"unavailable"`` -- never interpolated, never
backfilled from a terminal total (a per-candidate coordinate cannot be reconstructed from a sum).
This mirrors AscendGYM's rule and the repo's own "unmeasured is None, not zero" stance.

Kept dependency-free (math only) so it is unit-testable with no GPU and no agent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


UNAVAILABLE = "unavailable"

# The formula identifier stored next to a score, so a reader knows which window semantics it used.
STS_FORMULA = "linear-budget-delay-v1"


@dataclass(frozen=True)
class Checkpoint:
    """One evaluation's coordinate on the trajectory.

    ``cumulative_tokens`` is the total token cost spent by the moment this evaluation finished
    (failed / no-improvement attempts included); ``best_speedup`` is the best correctness-validated
    speedup available after it (>= 1; the reference is retained when nothing improved, so the first
    checkpoint's speedup is 1). ``tokens_available`` False marks an unknown cost: the presence of
    one such checkpoint makes the whole score ``unavailable`` rather than estimate it.
    """

    cumulative_tokens: int | None
    best_speedup: float
    tokens_available: bool = True


@dataclass(frozen=True)
class StsResult:
    """The STS verdict for one trajectory.

    ``score`` is the number, or ``UNAVAILABLE`` when any required cost is missing. The rest is the
    breakdown so a reader can see *why* (performance component vs delay penalty, the curve of best
    speedups, and the equivalent speedup ``2^(STS/100)``)."""

    score: float | str
    base_score: float
    delay_penalty: float
    budget_max: int
    improvements: int
    curve: list[tuple[int, float]]      # (cumulative_tokens, best_speedup) at each improvement
    s_at_bmax: float                    # best speedup reached within the budget
    s_equiv: float | None               # 2^(STS/100): the "effective" speedup STS stands for
    formula: str = STS_FORMULA

    @property
    def available(self) -> bool:
        return self.score != UNAVAILABLE


def _monotone_best(checkpoints: list[Checkpoint]) -> list[float]:
    """The running max of ``best_speedup`` (S_k is non-decreasing by definition; clamp anyway)."""
    out: list[float] = []
    running = 1.0
    for c in checkpoints:
        running = max(running, float(c.best_speedup))
        out.append(running)
    return out


def sts(checkpoints: list[Checkpoint], budget_max: int) -> StsResult:
    """The Speedup-Token Score of a trajectory under ``budget_max`` tokens.

    Only checkpoints with ``0 <= cumulative_tokens <= budget_max`` count toward the score (a
    checkpoint beyond the budget cannot move a score inside it). A checkpoint with an unknown cost
    (``tokens_available`` False, or ``cumulative_tokens`` None) makes the score ``unavailable`` --
    we do not interpolate missing coordinates. ``budget_max`` must be a positive token count.
    """
    if budget_max <= 0:
        raise ValueError(f"budget_max must be a positive token count, got {budget_max!r}")
    if not checkpoints:
        # No evaluations: no gain, no penalty -> STS is 0 (an explicit "nothing happened").
        return StsResult(score=0.0, base_score=0.0, delay_penalty=0.0, budget_max=budget_max,
                         improvements=0, curve=[], s_at_bmax=1.0, s_equiv=1.0)

    # Accounting gate first: a missing cost anywhere makes the number meaningless.
    for c in checkpoints:
        if (not c.tokens_available) or c.cumulative_tokens is None:
            return StsResult(score=UNAVAILABLE, base_score=0.0, delay_penalty=0.0,
                             budget_max=budget_max, improvements=0, curve=[],
                             s_at_bmax=float(_monotone_best(checkpoints)[-1]),
                             s_equiv=None)

    best = _monotone_best(checkpoints)
    # Only in-window checkpoints score; keep their (tokens, best) pairs.
    window = [(int(c.cumulative_tokens), best[i]) for i, c in enumerate(checkpoints)
              if 0 <= int(c.cumulative_tokens) <= budget_max]
    if not window:
        # Every evaluation landed beyond the budget: nothing inside the window improved.
        return StsResult(score=0.0, base_score=0.0, delay_penalty=0.0, budget_max=budget_max,
                         improvements=0, curve=[], s_at_bmax=1.0, s_equiv=1.0)

    prev_log = math.log2(1.0)          # S_0 = 1
    penalty = 0.0
    improvements = 0
    curve: list[tuple[int, float]] = []
    for tokens, s in window:
        delta = math.log2(s) - prev_log
        if delta > 0.0:                # an improvement event: bill the late-arrival penalty
            penalty += (tokens / budget_max) * delta
            curve.append((tokens, s))
            improvements += 1
        prev_log = math.log2(s)

    s_final = window[-1][1]
    base_score = 100.0 * math.log2(s_final)
    delay_penalty = 50.0 * penalty
    score = base_score - delay_penalty
    return StsResult(score=score, base_score=base_score, delay_penalty=delay_penalty,
                     budget_max=budget_max, improvements=improvements, curve=curve,
                     s_at_bmax=s_final, s_equiv=2.0 ** (score / 100.0))


# ---------------------------------------------------------------- aggregates (AscendGYM A6)
# Geometric-mean speedup, fast_p and Cost-to-Gain answer "how much, how broadly, and at what
# marginal cost" -- three questions a single final number cannot separate.
_INF = float("inf")


def gm_speedup(speedups) -> float:
    """Geometric-mean speedup across tasks (no-improvement tasks carry 1.0, equal weight).

    Empty input -> 1.0 (nothing measured is not a gain). A non-positive speedup is clamped to a
    tiny positive floor so a zero reading cannot make the log undefined."""
    vals = [max(float(s), 1e-12) for s in speedups]
    if not vals:
        return 1.0
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def fast_p(speedups, p: float) -> float:
    """The fraction of tasks whose speedup is strictly greater than ``p`` (KernelBench fast_p).

    ``p >= 1`` in practice; an empty input is 0.0 (no task cleared the bar)."""
    vals = list(speedups)
    if not vals:
        return 0.0
    return sum(1 for s in vals if float(s) > p) / len(vals)


def ctg(checkpoints: list[Checkpoint], delta: float, *, ref_index: int = 0) -> float:
    """Cost-to-Gain: tokens spent from checkpoint ``ref_index`` to reach a ``delta`` relative gain.

    From reference checkpoint ``r`` (speedup ``S_r``), the smallest ``B_k - B_r`` over later
    checkpoints whose running best reaches ``(1+delta)·S_r``; ``+inf`` when the target is not
    reached (AscendGYM's "empty set is +inf"). ``delta`` is a fraction (0.01 / 0.05 / 0.10).

    Returns ``+inf`` (not a number) when a required token cost is unknown -- the same discipline
    as :func:`sts`: an unmeasurable cost cannot yield a finite CTG, so it is not estimated.
    """
    if not (0 <= ref_index < len(checkpoints)):
        raise IndexError(f"ref_index {ref_index} out of range for {len(checkpoints)} checkpoints")
    ref = checkpoints[ref_index]
    if (ref.cumulative_tokens is None) or (not ref.tokens_available):
        return _INF
    best = _monotone_best(checkpoints)
    target = (1.0 + float(delta)) * best[ref_index]
    out = _INF
    for k in range(ref_index + 1, len(checkpoints)):
        c = checkpoints[k]
        if (c.cumulative_tokens is None) or (not c.tokens_available):
            return _INF          # a missing coordinate inside the window -> cannot price the gain
        if best[k] >= target:
            out = min(out, int(c.cumulative_tokens) - int(ref.cumulative_tokens))
    return out


def render_sts(res: StsResult) -> str:
    """A one-block human digest of an STS verdict (number or ``unavailable`` + the breakdown)."""
    if not res.available:
        return (f"STS: unavailable (a checkpoint has no token cost; not estimated)\n"
                f"  formula: {res.formula}")
    lines = [f"STS: {res.score:.2f}  (base {res.base_score:+.2f} − delay {res.delay_penalty:.2f})",
             f"  budget {res.budget_max} tokens, {res.improvements} improvement(s), "
             f"S@budget {res.s_at_bmax:.3f}, S_equiv {res.s_equiv:.3f}",
             f"  formula: {res.formula}"]
    for tokens, s in res.curve:
        lines.append(f"    {tokens:>8} tok -> {s:.3f}x")
    return "\n".join(lines)
