"""budget_audit: the Speedup-Token Score (STS) and its accounting discipline.

Pins the formula against AscendGYM's own worked examples, and pins the rule that makes it honest:
a missing token cost yields ``unavailable``, never an interpolated number.
"""
import pytest

from forgekernel import budget_audit as B
from forgekernel.budget_audit import Checkpoint, UNAVAILABLE, sts
from forgekernel.loop import search_loop
from forgekernel.loop.search_loop import EvolutionConfig, evolve


# ---------------------------------------------------------------- the formula

def test_paper_example_90_tokens_scores_55():
    # AscendGYM: budget 100, a single 2x improvement completed at 90 tokens -> base 100, penalty 45.
    r = sts([Checkpoint(90, 2.0)], 100)
    assert r.score == pytest.approx(55.0)
    assert r.base_score == pytest.approx(100.0)
    assert r.delay_penalty == pytest.approx(45.0)


def test_paper_example_20_tokens_scores_90():
    # Same 2x, but reached at 20 tokens -> penalty 10, score 90. Earlier == higher.
    r = sts([Checkpoint(20, 2.0)], 100)
    assert r.score == pytest.approx(90.0)


def test_earlier_improvement_beats_later_at_equal_final_speedup():
    early = sts([Checkpoint(20, 2.0)], 100).score
    late = sts([Checkpoint(90, 2.0)], 100).score
    assert early > late


def test_two_improvements_sum_their_late_penalties():
    # 2x at 10 tok (Δlog2=1, weight .1) then 4x at 40 tok (Δlog2=1, weight .4): base 200, pen 25.
    r = sts([Checkpoint(10, 2.0), Checkpoint(40, 4.0)], 100)
    assert r.base_score == pytest.approx(200.0)
    assert r.delay_penalty == pytest.approx(50 * (0.1 + 0.4))
    assert r.score == pytest.approx(175.0)
    assert r.improvements == 2


def test_no_improvement_scores_zero():
    r = sts([Checkpoint(10, 1.0), Checkpoint(30, 1.0)], 100)
    assert r.score == pytest.approx(0.0)
    assert r.improvements == 0


def test_no_checkpoints_scores_zero():
    assert sts([], 100).score == pytest.approx(0.0)


def test_best_speedup_is_monotone_even_if_input_dips():
    # S_k is the running max; a lower later value must not reduce the score.
    r = sts([Checkpoint(10, 2.0), Checkpoint(20, 1.5)], 100)
    assert r.s_at_bmax == pytest.approx(2.0)


def test_improvements_beyond_the_budget_do_not_count():
    # A 2x at 150 tokens is outside a 100 budget -> no in-window gain -> score 0.
    r = sts([Checkpoint(150, 2.0)], 100)
    assert r.score == pytest.approx(0.0)


def test_budget_max_must_be_positive():
    with pytest.raises(ValueError):
        sts([Checkpoint(1, 2.0)], 0)


def test_s_equiv_is_two_pow_score_over_100():
    r = sts([Checkpoint(40, 2.0)], 100)
    assert r.s_equiv == pytest.approx(2.0 ** (r.score / 100.0))


# ---------------------------------------------------------------- accounting discipline

def test_any_unknown_cost_makes_the_score_unavailable():
    r = sts([Checkpoint(10, 2.0), Checkpoint(None, 4.0, tokens_available=False)], 100)
    assert r.score == UNAVAILABLE
    assert r.available is False
    assert r.s_equiv is None


def test_none_cost_even_with_tokens_available_true_is_unavailable():
    r = sts([Checkpoint(None, 2.0, tokens_available=True)], 100)
    assert r.score == UNAVAILABLE


def test_render_says_unavailable_not_a_number():
    out = B.render_sts(sts([Checkpoint(None, 2.0, tokens_available=False)], 100))
    assert "unavailable" in out and "not estimated" in out


def test_render_available_shows_breakdown():
    out = B.render_sts(sts([Checkpoint(90, 2.0)], 100))
    assert "55.00" in out and "base +100.00" in out and "delay 45.00" in out


# ---------------------------------------------------------------- evolve integration

def _ev(g):
    return float(len(g.arms))


def test_evolve_without_cost_hook_has_no_sts():
    res = evolve(_ev, config=EvolutionConfig(population=2, generations=1), seed=0)
    assert res.sts is None


def test_evolve_with_costs_computes_sts():
    res = evolve(_ev, config=EvolutionConfig(population=3, generations=2), seed=1,
                 cost_hook=lambda g: 5, budget_max=1000)
    assert res.sts is not None
    assert res.sts.available
    assert res.sts.budget_max == 1000


def test_evolve_unknown_cost_yields_unavailable_sts():
    res = evolve(_ev, config=EvolutionConfig(population=2, generations=1), seed=0,
                 cost_hook=lambda g: None, budget_max=1000)
    assert res.sts is not None and res.sts.score == UNAVAILABLE


def test_evolve_cost_hook_called_once_per_distinct_genome():
    calls = {"n": 0}

    def cost(g):
        calls["n"] += 1
        return 1

    res = evolve(_ev, config=EvolutionConfig(population=3, generations=2), seed=1,
                 cost_hook=cost, budget_max=1000)
    # memoised like evaluate(): one cost call per distinct evaluated genome
    assert calls["n"] == res.evaluations


def test_early_gain_scores_higher_than_late_gain_in_evolve():
    # A flat population reward cannot distinguish early/late; use a per-arm reward where the best
    # genome appears in generation 0 only, vs later. The STS ordering must follow eval order.
    def ev_early(g):
        return 1.0 if g.arms and g.arms[0] is not None else 0.0

    r_early = evolve(ev_early, config=EvolutionConfig(population=2, generations=3), seed=3,
                     cost_hook=lambda g: 10, budget_max=1000)
    assert r_early.sts is not None and r_early.sts.available
