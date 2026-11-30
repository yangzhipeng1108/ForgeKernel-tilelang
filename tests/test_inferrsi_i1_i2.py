"""InferRSI I1 (knowledge on/off paired A/B) and I2 (diagnose-before-retrieve gate).

Both are pure: no GPU, no agent, no filesystem. This pins the statistical discipline (missing
pairs stay in the denominator; directions are descriptive, not significance tests) and the gate's
three states.
"""
import math

import pytest

from forgekernel import knowledge_ab as K
from forgekernel import diagnosis_gate as G


# ---------------------------------------------------------------- I1: paired A/B

def test_improvement_when_on_beats_off():
    pairs = [K.Pair("t1", on_speedup=1.5, off_speedup=1.2),
             K.Pair("t2", on_speedup=2.0, off_speedup=1.5)]
    r = K.compare_knowledge(pairs)
    assert r["overall_direction"] == K.IMPROVEMENT
    assert r["speedup_direction"] == K.IMPROVEMENT
    assert r["conclusive"] is True
    assert r["by_metric"][K.SPEEDUP]["median_ratio"] == pytest.approx(
        math.exp((math.log(1.5 / 1.2) + math.log(2.0 / 1.5)) / 2))


def test_no_gain_within_neutral_band():
    pairs = [K.Pair("t1", on_speedup=1.20, off_speedup=1.20)]
    assert K.compare_knowledge(pairs)["overall_direction"] == K.NO_GAIN


def test_regression_when_on_is_worse():
    pairs = [K.Pair("t1", on_speedup=1.0, off_speedup=1.5)]
    assert K.compare_knowledge(pairs)["overall_direction"] == K.REGRESSION


def test_missing_side_stays_in_denominator():
    # one valid pair, one with a missing off side: valid stays 1, total stays 2
    pairs = [K.Pair("t1", on_speedup=1.5, off_speedup=1.2),
             K.Pair("t2", on_speedup=None, off_speedup=1.5)]
    r = K.compare_knowledge(pairs, minimum_pairs=1)
    s = r["by_metric"][K.SPEEDUP]
    assert s["valid"] == 1 and s["total"] == 2


def test_too_few_valid_pairs_is_insufficient():
    pairs = [K.Pair("t1", on_speedup=1.5, off_speedup=1.2),
             K.Pair("t2", on_speedup=None, off_speedup=1.5)]
    r = K.compare_knowledge(pairs, minimum_pairs=2)
    assert r["overall_direction"] == K.INSUFFICIENT
    assert r["conclusive"] is False


def test_tradeoff_when_speedup_up_but_tokens_up():
    pairs = [K.Pair("t1", on_speedup=1.5, off_speedup=1.2, on_tokens=2000, off_tokens=1000)]
    r = K.compare_knowledge(pairs, metrics=(K.SPEEDUP, K.TOKENS))
    assert r["speedup_direction"] == K.IMPROVEMENT
    assert r["overall_direction"] == K.TRADEOFF          # more speed but more tokens
    assert r["cost_directions"] == {K.TOKENS: K.REGRESSION}


def test_cost_metric_normalised_smaller_is_better():
    # wall down with KB on = good (a positive on-better log ratio), not a regression
    pairs = [K.Pair("t1", on_speedup=1.0, off_speedup=1.0,
                    on_wall_seconds=80.0, off_wall_seconds=100.0)]
    r = K.compare_knowledge(pairs, metrics=(K.SPEEDUP, K.WALL))
    assert r["by_metric"][K.WALL]["direction"] == K.IMPROVEMENT


def test_zero_or_negative_is_invalid_for_that_metric():
    pairs = [K.Pair("t1", on_speedup=0.0, off_speedup=1.2)]
    r = K.compare_knowledge(pairs, minimum_pairs=1)
    assert r["by_metric"][K.SPEEDUP]["valid"] == 0
    assert r["overall_direction"] == K.INSUFFICIENT


def test_neutral_band_suppresses_small_gain():
    pairs = [K.Pair("t1", on_speedup=1.02, off_speedup=1.0)]
    assert K.compare_knowledge(pairs)["overall_direction"] == K.IMPROVEMENT   # band 0
    assert K.compare_knowledge(pairs, neutral_band=0.05)["overall_direction"] == K.NO_GAIN


def test_report_is_descriptive_not_significance_claim():
    r = K.compare_knowledge([K.Pair("t1", on_speedup=1.5, off_speedup=1.2)])
    assert "not a statistical" in r["note"] and "not a general claim" in r["note"]
    assert "IMPROVEMENT" in K.render_knowledge_ab(r)


# ---------------------------------------------------------------- I2: diagnose-before-retrieve

def test_gate_withholds_without_diagnosis():
    d = G.retrieval_gate(G.DiagnosisBasis())
    assert d.allowed is False and d.status == G.NEED_DIAGNOSIS


def test_gate_withholds_cause_without_evidence():
    d = G.retrieval_gate(G.DiagnosisBasis("G2@decision-3", evidence_count=0))
    assert d.allowed is False and d.status == G.NEED_EVIDENCE


def test_gate_allows_with_cause_and_evidence():
    d = G.retrieval_gate(G.DiagnosisBasis("G2@decision-3", evidence_count=2))
    assert d.allowed is True and d.status == G.ALLOW


def test_basis_from_meta_record_reads_cause_locus_and_readings():
    rec = {"cause_class": "G2", "deficient_locus": "decision-3", "probe_readings": [{"a": 1}]}
    b = G.basis_from_meta_record(rec)
    assert b.bottleneck == "G2@decision-3" and b.evidence_count == 1
    assert G.retrieval_gate(b).status == G.ALLOW


def test_basis_from_empty_record_is_need_diagnosis():
    assert G.retrieval_gate(G.basis_from_meta_record({})).status == G.NEED_DIAGNOSIS


def test_render_gate_is_one_line_status():
    out = G.render_gate(G.retrieval_gate(G.DiagnosisBasis()))
    assert out.startswith("[diagnosis-gate] need-diagnosis:")
