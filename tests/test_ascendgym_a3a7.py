"""AscendGYM A3-A7 borrowings: experience lessons, 3-way feedback, aggregate metrics, task
metadata, and the post-stop re-eval contract.

Each is a pure helper (parse/aggregate/classify) so these run on a CPU box with no GPU.
"""
import math
import types

import pytest

from forgekernel import budget_audit as B
from forgekernel.budget_audit import Checkpoint
from forgekernel.inner import results
from forgekernel.loop import search_loop
from forgekernel import task as task_mod


# ---------------------------------------------------------------- A4: 3-way feedback

def test_feedback_build_failure_is_distinct_from_numerical_failure():
    t = results.feedback_triplet("nvcc: error: k.cu: undefined reference to run\n")
    assert t["build_ok"] is False            # never ran
    assert t["correct"] is None              # no verdict, not "False"
    assert t["perf_measured"] is None


def test_feedback_correct_and_timed():
    out = ("  PASS a\n  PASS b\nall 2 cases PASS\n=== JSON ===\n"
           '{"correctness":{"pass":true},"performance":{"bwd_median_ms":1.2}}')
    t = results.feedback_triplet(out)
    assert t == {"build_ok": True, "correct": True, "perf_measured": True}


def test_feedback_numerical_failure_still_builds_and_times():
    out = ("  FAIL a\na 1/2 FAILED\n=== JSON ===\n"
           '{"correctness":{"pass":false},"performance":{"bwd_median_ms":1.2}}')
    t = results.feedback_triplet(out)
    assert t["build_ok"] is True and t["correct"] is False and t["perf_measured"] is True


def test_feedback_ran_but_untimed():
    out = "  PASS a\nall 1 cases PASS\n"    # no JSON timing block
    t = results.feedback_triplet(out)
    assert t["build_ok"] is True and t["correct"] is True and t["perf_measured"] is False


def test_feedback_ambiguous_is_none_not_guessed():
    t = results.feedback_triplet("just some prose, nothing to parse")
    assert t == {"build_ok": None, "correct": None, "perf_measured": None}


# ---------------------------------------------------------------- A6: aggregates

def test_gm_speedup_is_geometric_mean():
    assert B.gm_speedup([1.0, 4.0]) == pytest.approx(2.0)
    assert B.gm_speedup([]) == 1.0
    assert B.gm_speedup([2.0, 2.0, 2.0]) == pytest.approx(2.0)


def test_fast_p_fraction_above_threshold():
    assert B.fast_p([1.0, 2.5, 3.0], 2.0) == pytest.approx(2 / 3)
    assert B.fast_p([1.0], 1.0) == 0.0       # strictly greater
    assert B.fast_p([], 2.0) == 0.0


def test_ctg_tokens_to_reach_relative_gain():
    cps = [Checkpoint(10, 1.0), Checkpoint(30, 1.1), Checkpoint(50, 1.2)]
    assert B.ctg(cps, 0.10) == pytest.approx(20)    # from 1.0 -> 1.1 at 30 tok (30-10)
    assert B.ctg(cps, 0.20) == pytest.approx(40)    # from 1.0 -> 1.2 at 50 tok


def test_ctg_inf_when_target_unreached():
    cps = [Checkpoint(10, 1.0), Checkpoint(30, 1.05)]
    assert math.isinf(B.ctg(cps, 0.10))


def test_ctg_inf_when_cost_unknown():
    cps = [Checkpoint(10, 1.0), Checkpoint(None, 1.2, tokens_available=False)]
    assert math.isinf(B.ctg(cps, 0.10))


def test_ctg_from_later_reference_checkpoint():
    cps = [Checkpoint(10, 1.0), Checkpoint(30, 1.1), Checkpoint(50, 1.2)]
    # from 1.1 (ref_index 1) +10% -> 1.21 -> not reached (max 1.2)
    assert math.isinf(B.ctg(cps, 0.10, ref_index=1))


# ---------------------------------------------------------------- A3: lessons

def _rec(it, verdict, change, dev, correct=True):
    return types.SimpleNamespace(iter=it, verdict=verdict, change=change, correctness=correct,
                                 vs_ref=None, vs_ref_device=dev, vs_ref_server=None)


def test_lessons_strategy_and_code_gated_by_positive_reward():
    records = [_rec(0, "KEEP", "raise occupancy", dev=1.2),
               _rec(1, "KEEP", "retile the gemm block", dev=1.4),
               _rec(2, "REVERT", "swizzle attempt", dev=None)]
    out = search_loop.lessons(records)
    arms = {s["arm"] for s in out["strategy"]}
    assert "retile" in arms and "swizzle" not in arms      # only the one that paid
    assert [c["change"] for c in out["code"]] == ["retile the gemm block"]


def test_lessons_empty_when_nothing_paid():
    records = [_rec(0, "KEEP", "raise occupancy", dev=1.0),
               _rec(1, "REVERT", "retile", dev=None)]
    out = search_loop.lessons(records)
    assert out == {"strategy": [], "code": []}


def test_lessons_respects_min_reward_threshold():
    records = [_rec(0, "KEEP", "raise occupancy", dev=1.2),
               _rec(1, "KEEP", "retile", dev=1.25)]     # 0.05 gain
    out = search_loop.lessons(records, min_reward=0.1)
    assert out["code"] == []                              # 0.05 < 0.1 threshold


# ---------------------------------------------------------------- A7: task metadata

def test_read_difficulty_accepts_1_to_3_and_rejects_junk():
    probs = []
    assert task_mod._read_difficulty({"difficulty": 2}, probs) == 2 and not probs
    assert task_mod._read_difficulty({}, probs) is None and not probs
    assert task_mod._read_difficulty({"difficulty": 4}, probs) is None and probs
    probs2 = []
    assert task_mod._read_difficulty({"difficulty": True}, probs2) is None and probs2


def test_read_context_accepts_table_and_rejects_scalar():
    probs = []
    ctx = {"model": "qwen", "tp": 8, "dtype": "bf16"}
    assert task_mod._read_context({"context": ctx}, probs) == ctx and not probs
    assert task_mod._read_context({}, probs) == {} and not probs
    assert task_mod._read_context({"context": "nope"}, probs) == {} and probs


def test_task_has_difficulty_and_context_fields():
    import dataclasses
    names = {f.name for f in dataclasses.fields(task_mod.Task)}
    assert {"difficulty", "context"} <= names


# ---------------------------------------------------------------- A5: re-eval contract

def test_best_confirmation_is_outside_the_iteration_stream():
    # The post-stop confirmation re-measures the best sha but appends no IterationRecord: it
    # reads the records and returns a dict. Pin that it does not write to status_path.
    import inspect
    from forgekernel.loop import best_confirmation
    src = inspect.getsource(best_confirmation.run_best_confirmation)
    assert "append_record" not in src and "save_records" not in src and "write_record" not in src
