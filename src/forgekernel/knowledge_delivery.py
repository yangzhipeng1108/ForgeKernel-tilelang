"""Knowledge delivery budget, content hash, and delivery-vs-use accounting (InferRSI I3)

When ForgeKernel hands a KB card / prompt-context to the student, three disciplines matter (and
InferRSI pins all three):

1. **Budget** -- a delivery has a byte allowance (``context_bytes``, default 64 KiB). An over-budget
   delivery stays *visible as delivered* (it happened) but is flagged, so a comparison can exclude
   the pair rather than silently leak the budget.
2. **Content hash** -- each card's body is hashed (sha256 of its UTF-8 bytes), so the delivered
   revision is verifiable later; a changed body is a changed treatment, not the same experiment.
3. **Delivery ≠ use** -- a card being *available* is not it being *used*. A delivered-but-uncited
   card is ``unknown`` (we do not claim it shaped the outcome); citing something never delivered is
   an ``invalid_citation``. Only an actual citation counts as ``used``.

Pure: no filesystem, no agent -- the caller supplies bodies and citations.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


DEFAULT_CONTEXT_BYTES = 65536

# Delivery / citation states.
USED = "used"
UNKNOWN = "unknown"
INVALID_CITATION = "invalid_citation"


def card_digest(body: str) -> str:
    """sha256 hex of a card/prompt body's UTF-8 bytes (the delivered-revision fingerprint)."""
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def body_bytes(body: str) -> int:
    """The UTF-8 byte length of a delivered body (the quantity a context budget counts)."""
    return len(body.encode("utf-8"))


@dataclass(frozen=True)
class Delivery:
    """One delivered card/context: its ref, its body, and the body's revision tag."""

    ref: str
    body: str
    revision: str = ""

    @property
    def digest(self) -> str:
        return card_digest(self.body)

    @property
    def bytes(self) -> int:
        return body_bytes(self.body)


@dataclass(frozen=True)
class DeliveryReport:
    total_bytes: int
    limit_bytes: int
    over_budget: bool
    cards: list = field(default_factory=list)    # [{ref, bytes, digest, revision, over_budget}]


def delivery_report(deliveries, limit_bytes: int = DEFAULT_CONTEXT_BYTES) -> DeliveryReport:
    """Summarise a set of deliveries against a byte budget.

    ``over_budget`` is True when the summed UTF-8 bytes exceed ``limit_bytes``. Per-card
    ``over_budget`` flags any single card over the same limit (a card is delivered either way; the
    flag is what a comparison excludes on)."""
    cards = []
    total = 0
    for d in deliveries:
        b = d.bytes
        total += b
        cards.append({"ref": d.ref, "bytes": b, "digest": d.digest, "revision": d.revision,
                      "over_budget": b > limit_bytes})
    return DeliveryReport(total_bytes=total, limit_bytes=limit_bytes,
                          over_budget=total > limit_bytes, cards=cards)


def usage_ledger(delivered_refs, cited_refs) -> dict:
    """Per-ref delivery-vs-use state: ``{ref: USED|UNKNOWN}`` plus invalid citations.

    ``delivered_refs`` is what was actually delivered; ``cited_refs`` is what the agent cited as
    used. A delivered ref that was cited is ``USED``; delivered-but-uncited is ``UNKNOWN`` (delivery
    does not prove use). A cited ref that was never delivered is collected under
    ``invalid_citations`` -- you cannot use what you were not given (it also catches a "citation" to
    something outside the managed-knowledge treatment)."""
    delivered = list(dict.fromkeys(delivered_refs))
    cited = set(cited_refs)
    states = {ref: (USED if ref in cited else UNKNOWN) for ref in delivered}
    invalid = sorted(cited - set(delivered))
    return {"states": states,
            "used": [r for r, s in states.items() if s == USED],
            "unknown": [r for r, s in states.items() if s == UNKNOWN],
            "invalid_citations": invalid}


def render_delivery(report: DeliveryReport, ledger: dict) -> str:
    """One block: budget usage and the delivery-vs-use split."""
    b = f"{report.total_bytes}/{report.limit_bytes} bytes"
    flag = " OVER-BUDGET" if report.over_budget else ""
    lines = [f"knowledge delivery: {b}{flag}",
             f"  cards: {len(report.cards)}",
             f"  used (cited): {len(ledger['used'])} | delivered-not-cited (unknown): "
             f"{len(ledger['unknown'])} | invalid citations: {len(ledger['invalid_citations'])}"]
    return "\n".join(lines)
