"""InferRSI I3 (delivery budget/hash/use), I4 (freeze digest + resume), I5 (evidence unknown),
I7 (offline HTML dashboard). All pure -- no GPU, no filesystem, no agent.
"""
import pytest

from forgekernel import knowledge_delivery as D
from forgekernel import freeze as F
from forgekernel import evidence_ledger as E
from forgekernel import dashboard as DB


# ---------------------------------------------------------------- I3

def test_card_digest_is_stable_and_byte_count_utf8():
    assert D.card_digest("hello") == D.card_digest("hello")
    assert D.card_digest("a") != D.card_digest("b")
    assert D.body_bytes("中文") == 6        # 3 UTF-8 bytes each


def test_delivery_over_budget_flag():
    ok = D.delivery_report([D.Delivery("a", "x" * 10)], limit_bytes=100)
    assert ok.over_budget is False and ok.total_bytes == 10
    over = D.delivery_report([D.Delivery("a", "x" * 200)], limit_bytes=100)
    assert over.over_budget is True and over.cards[0]["over_budget"] is True


def test_delivery_not_use_and_invalid_citation():
    led = D.usage_ledger(["card-a", "card-b"], ["card-a", "phantom"])
    assert led["states"]["card-a"] == D.USED
    assert led["states"]["card-b"] == D.UNKNOWN      # delivered, not cited
    assert led["invalid_citations"] == ["phantom"]    # cited, never delivered
    assert led["used"] == ["card-a"]


# ---------------------------------------------------------------- I4

def test_config_digest_binds_values_and_sources():
    a = F.config_digest({"x": 1}, {"x": "file"})
    b = F.config_digest({"x": 1}, {"x": "file"})
    c = F.config_digest({"x": 1}, {"x": "cli"})       # same value, different provenance
    assert a == b and a != c


def test_resume_decisions():
    fc = F.freeze_config({"rounds": 8}, {"rounds": "cli"})
    assert F.resume_decision(found_digest=None, expected_digest=fc["digest"]) == F.PREPARE
    assert F.resume_decision(found_digest=fc["digest"], expected_digest=fc["digest"]) == F.RESUME
    assert F.resume_decision(found_digest="other", expected_digest=fc["digest"]) == F.REFUSE


def test_refuse_reason_mentions_never_overwrite():
    fc = F.freeze_config({"a": 1})
    reason = F.resume_reason(F.REFUSE, found_digest="deadbeef", expected_digest=fc["digest"])
    assert "never re-prepare" in reason or "refusing" in reason


# ---------------------------------------------------------------- I5

def test_tokens_unknown_when_any_attempt_incomplete():
    r = E.attempt_tokens([{"complete": True, "tokens": 100}, {"complete": False, "tokens": None}])
    assert r.total is None and r.coverage == "partial" and r.subtotal == 100
    assert "not estimated" in r.reason


def test_tokens_exact_when_all_complete():
    r = E.attempt_tokens([{"complete": True, "tokens": 100}, {"complete": True, "tokens": 50}])
    assert r.total == 150 and r.coverage == "complete"


def test_wall_from_native_window_only():
    assert E.attempt_wall(10, 25).seconds == pytest.approx(15.0)
    assert E.attempt_wall(10, 5).seconds is None            # ends before start
    assert E.attempt_wall(None, 25).seconds is None          # missing boundary


def test_collect_is_immutable_on_recollect():
    rec, first = E.collect_once(None, 1, "completed", True, {"x": 1})
    assert first is False
    rec2, again = E.collect_once(rec, 1, "failed", False, {"x": 2})
    assert again is True and rec2.classification == "completed" and rec2.eligible is True


def test_reverification_failed_makes_cost_unknown_but_keeps_record():
    rec, _ = E.collect_once(None, 1, "completed", True)
    rv = E.reverify(rec, current_valid=False, gaps=["digest changed"])
    assert rv.effective_cost_known is False
    assert rv.recorded.classification == "completed"        # record stands


def test_record_ownership_rejects_foreign_or_wrong_attempt():
    assert E.check_record_ownership({"id": "t1", "attempt": 2}, trial="t1", attempt=2) is None
    assert E.check_record_ownership({"id": "t1", "attempt": 1}, trial="t2", attempt=1) is not None
    assert E.check_record_ownership({"id": "t1", "attempt": 1}, trial="t1", attempt=2) is not None
    # record written before retries existed: no attempt field -> attempt 1
    assert E.check_record_ownership({"id": "t1"}, trial="t1", attempt=1) is None


# ---------------------------------------------------------------- I7

def test_dashboard_renders_self_contained_html_and_verifies():
    run = {"task": "rmsnorm", "verdict": "KEEP",
           "metrics": {"ms": {"baseline": 1.2, "candidate": 1.0, "ratio": 1.2}},
           "rounds": [{"round": 0, "best_speedup": 1.2, "verdict": "KEEP"}],
           "gates": {"graph": True, "parity": True}}
    body, digest = DB.render_dashboard(run)
    assert body.startswith("<!doctype html>") and "rmsnorm" in body
    assert "1.200x" in body and "KEEP" in body
    assert DB.verify_dashboard(body, digest) is True
    assert "facts_sha256" in digest and digest["sections"]["metrics"] == "metrics"


def test_dashboard_detects_drift():
    body, digest = DB.render_dashboard({"task": "x"})
    assert DB.verify_dashboard(body + "<!-- tampered -->", digest) is False
