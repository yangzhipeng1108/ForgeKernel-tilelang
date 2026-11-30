"""Diagnose-before-retrieve gate: no KB lookup until a measured bottleneck is on record (InferRSI I2)

InferRSI requires a **diagnosis** -- the measured bottleneck plus the evidence that produced it --
*before* the agent may consult the knowledge base; retrieval is optional and follows the diagnosis.
That ordering matters: knowledge should answer "I measured this bottleneck, what do I do?", not
prime the agent to guess. ForgeKernel has the diagnosis artefacts (``meta_trajectory.MetaRecord``:
``cause_class`` / ``deficient_locus`` / ``patch_direction`` + ``probe_readings``) and the KB, but no
gate tying retrieval to a prior diagnosis.

This module is the **pure gate**: given a diagnosis basis it answers whether KB retrieval is
allowed, and if not, what to tell the agent instead. It reads no files and starts nothing.
"""

from __future__ import annotations

from dataclasses import dataclass


ALLOW = "allow"                 # a measured diagnosis exists -> retrieval permitted
NEED_DIAGNOSIS = "need-diagnosis"   # none yet -> prompt the agent to diagnose first
NEED_EVIDENCE = "need-evidence"     # a cause is named but no measurement backs it


@dataclass(frozen=True)
class DiagnosisBasis:
    """What the gate needs to know about the current round's diagnosis.

    ``bottleneck``: the named cause / deficient locus (empty = no diagnosis yet).
    ``evidence_count``: how many concrete readings back it (``probe_readings`` etc.); a named cause
    with zero readings is a guess, not a diagnosis."""

    bottleneck: str = ""
    evidence_count: int = 0

    @property
    def has_diagnosis(self) -> bool:
        return bool(self.bottleneck.strip())


@dataclass(frozen=True)
class GateDecision:
    allowed: bool
    status: str                     # ALLOW | NEED_DIAGNOSIS | NEED_EVIDENCE
    reason: str


def retrieval_gate(basis: DiagnosisBasis) -> GateDecision:
    """Decide whether KB retrieval is allowed *before* it happens.

    - no named bottleneck -> ``NEED_DIAGNOSIS``: the agent must record the measured bottleneck
      (cause + locus) first; KB lookup is withheld until it does.
    - a bottleneck but no evidence reading -> ``NEED_EVIDENCE``: a cause with nothing measured
      behind it is a guess; retrieval is withheld so the agent measures before consulting knowledge.
    - bottleneck + evidence -> ``ALLOW``.

    Retrieval is "withheld" not "crashed": the caller returns the reason to the agent (and may still
    let it proceed if a config opts out), so this is a *soft* gate by construction -- the decision
    and its reason are the contract, the enforcement point is the caller's.
    """
    if not basis.has_diagnosis:
        return GateDecision(False, NEED_DIAGNOSIS,
                            "no measured bottleneck on record yet: profile the workload and record "
                            "the diagnosed cause + locus before consulting the knowledge base")
    if basis.evidence_count <= 0:
        return GateDecision(False, NEED_EVIDENCE,
                            f"bottleneck {basis.bottleneck!r} is named but no measurement backs it: "
                            f"record the evidence (a probe reading / timing), then consult knowledge")
    return GateDecision(True, ALLOW,
                        f"diagnosed {basis.bottleneck!r} with {basis.evidence_count} reading(s); "
                        f"knowledge retrieval allowed")


def basis_from_meta_record(rec) -> DiagnosisBasis:
    """Build a :class:`DiagnosisBasis` from a ``meta_trajectory.MetaRecord`` (or a mapping).

    The bottleneck is the diagnosed cause/locus; the evidence count is the number of concrete
    probe readings recorded for it. A record missing either attribute reads as "no diagnosis"."""
    def get(name, default=None):
        if isinstance(rec, dict):
            return rec.get(name, default)
        return getattr(rec, name, default)

    cause = str(get("cause_class", "") or "").strip()
    locus = str(get("deficient_locus", "") or "").strip()
    bottleneck = f"{cause}@{locus}" if (cause and locus) else (cause or locus)
    readings = get("probe_readings", []) or []
    try:
        evidence_count = len(readings)
    except TypeError:
        evidence_count = 0
    return DiagnosisBasis(bottleneck=bottleneck, evidence_count=evidence_count)


def render_gate(decision: GateDecision) -> str:
    """One line: the gate's status and reason (for a prompt / log)."""
    return f"[diagnosis-gate] {decision.status}: {decision.reason}"
