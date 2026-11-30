"""Evidence accounting: unknown is unknown, never estimated (InferRSI I5)

Cost and time facts are only as good as their evidence. Four rules, made mechanical here:

1. **Tokens** -- a total is known only when *every* attempt has a complete usage export. If one is
   missing, the total is ``unknown`` (the observed subtotal may be shown as ``partial`` coverage);
   it is never completed by carrying an earlier partial observation forward, and a missing final
   counter is never replaced by a round subtotal.
2. **Wall time** -- taken only from the attempt's native session window (start/end). A missing or
   invalid window makes the duration ``unknown`` with a reason -- campaign start/end and receipt
   arrival are not boundaries.
3. **Immutable collection** -- an attempt is collected once; collecting it again returns the first
   record with ``already_collected`` and changes neither classification nor retry eligibility.
4. **Reverification is separate** -- re-reading evidence after collection is kept apart from the
   recorded result. If current evidence does not re-verify, the recorded success cost becomes
   ``unknown`` (the recorded classification still stands), never a re-labelled "not run".

Pure: no filesystem; the caller supplies the read facts.
"""

from __future__ import annotations

from dataclasses import dataclass, field


UNKNOWN = "unknown"


@dataclass(frozen=True)
class TokensResult:
    total: int | None            # None = unknown
    coverage: str                # "complete" | "partial" | "none"
    subtotal: int | None = None  # what was observed, even when total is unknown
    reason: str = ""

    @property
    def known(self) -> bool:
        return self.total is not None


def attempt_tokens(per_attempt: list) -> TokensResult:
    """Sum tokens across attempts only when *every* attempt has a complete export.

    ``per_attempt`` is a list of ``{"complete": bool, "tokens": int|None}``. Any incomplete/missing
    attempt -> ``total is None`` (``partial`` coverage shows the subtotal of the complete ones). All
    complete -> the exact sum. Empty -> ``none``."""
    if not per_attempt:
        return TokensResult(total=None, coverage="none", reason="no attempts")
    complete_vals = []
    all_complete = True
    for a in per_attempt:
        if a.get("complete") and isinstance(a.get("tokens"), int) and not isinstance(a.get("tokens"), bool):
            complete_vals.append(a["tokens"])
        else:
            all_complete = False
    subtotal = sum(complete_vals) if complete_vals else None
    if all_complete:
        return TokensResult(total=sum(complete_vals), coverage="complete", subtotal=subtotal)
    return TokensResult(total=None, coverage="partial" if complete_vals else "none",
                        subtotal=subtotal,
                        reason="an attempt lacks a complete usage export; total not estimated")


@dataclass(frozen=True)
class WallResult:
    seconds: float | None
    reason: str = ""

    @property
    def known(self) -> bool:
        return self.seconds is not None


def attempt_wall(started_at, ended_at) -> WallResult:
    """Attempt wall time from a native session window only; invalid -> unknown with a reason."""
    import math
    if (started_at is None) or (ended_at is None):
        return WallResult(None, "no native session window; wall time unknown")
    if not (isinstance(started_at, (int, float)) and isinstance(ended_at, (int, float))):
        return WallResult(None, "native session window is not numeric; wall time unknown")
    if not (math.isfinite(started_at) and math.isfinite(ended_at)):
        return WallResult(None, "native session window is non-finite; wall time unknown")
    if ended_at < started_at:
        return WallResult(None, "native session window ends before it starts; wall time unknown")
    return WallResult(float(ended_at - started_at))


@dataclass(frozen=True)
class CollectedAttempt:
    attempt: int
    classification: str            # e.g. "completed" | "failed" | "pending"
    eligible: bool
    payload: dict = field(default_factory=dict)


def collect_once(existing: CollectedAttempt | None, attempt: int, classification: str,
                 eligible: bool, payload: dict | None = None) -> tuple[CollectedAttempt, bool]:
    """Return ``(record, already_collected)``. A second collect returns the FIRST record unchanged
    (immutable), so a re-collect cannot re-classify an attempt or flip its retry eligibility."""
    if existing is not None:
        return existing, True
    return CollectedAttempt(attempt=attempt, classification=classification, eligible=eligible,
                            payload=dict(payload or {})), False


@dataclass(frozen=True)
class Reverification:
    recorded: CollectedAttempt
    still_valid: bool
    gaps: list = field(default_factory=list)

    @property
    def effective_cost_known(self) -> bool:
        """Cost is trusted only if current evidence re-verifies; else unknown (record stands)."""
        return self.still_valid and not self.gaps


def reverify(recorded: CollectedAttempt, *, current_valid: bool,
             gaps: list | None = None) -> Reverification:
    """Keep re-verification apart. A failed re-read does not change the recorded classification;
    it makes that attempt's *cost* unknown (``effective_cost_known`` False)."""
    return Reverification(recorded=recorded, still_valid=bool(current_valid),
                          gaps=list(gaps or []))


def check_record_ownership(record: dict, *, trial: str, attempt: int) -> str | None:
    """Why a collected record may not be used (None = it owns itself correctly).

    A record's ``id`` must be the trial that holds the reference and its ``attempt`` the attempt the
    reference stands for -- so two valid records exchanged between trials/attempts are refused."""
    rid = record.get("id")
    rattempt = record.get("attempt", 1)   # records written before retries existed are attempt 1
    if rid != trial:
        return f"record id {rid!r} != trial {trial!r} (foreign/exchanged record)"
    if rattempt != attempt:
        return f"record attempt {rattempt!r} != expected attempt {attempt!r}"
    return None


def render_evidence(tokens: TokensResult, wall: WallResult) -> str:
    t = f"{tokens.total} tokens" if tokens.known else f"tokens {UNKNOWN} ({tokens.coverage})"
    w = f"{wall.seconds:.3f}s" if wall.known else f"wall {UNKNOWN}"
    return f"evidence: {t}, {w}"
