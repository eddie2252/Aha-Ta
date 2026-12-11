from dataclasses import replace

import pytest

from engine.data_loader import SAMPLE_PATH, load_eateries
from engine.fitness import (
    DEFAULT_CONFIG,
    TERMS,
    FitnessConfig,
    amenities_score,
    score_plan,
    variety_score,
    walking_score,
)
from engine.models import Group, Member, Pick, Plan


@pytest.fixture(scope="module")
def eateries():
    return {e.id: e for e in load_eateries(SAMPLE_PATH)}


def group_h(**kwargs):
    """Budgets 150 / 100 / 100, needs outlets AND a table, ate at e1 yesterday."""
    defaults = dict(
        members=(Member("Ejong", 150), Member("Peer 1", 100), Member("Peer 2", 100)),
        break_minutes=60,
        needs_outlets=True,
        needs_table=True,
        yesterday_eatery_id="e1",
    )
    return Group(**{**defaults, **kwargs})


def plan_all(eatery_id, dish_id, price):
    return Plan(eatery_id, tuple(Pick(n, dish_id, "dish", price) for n in ("Ejong", "Peer 1", "Peer 2")))


# ---------- config ----------


def test_default_weights_add_up_to_one():
    assert sum(DEFAULT_CONFIG.weights.values()) == pytest.approx(1.0)
    assert set(DEFAULT_CONFIG.weights) == set(TERMS)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"walking": 0.5},  # sum is no longer 1
        {"walking": 0.45, "amenities": 0.25, "affordability": 0.10, "variety": 0.30, "fairness": "median"},
        {"walking": 1.2, "amenities": -0.2, "affordability": 0.0, "variety": 0.0},  # negative weight
        {"walk_cap_minutes": 0},
    ],
)
def test_bad_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        FitnessConfig(**kwargs)


# ---------- single terms ----------


def test_walking_score(eateries):
    assert walking_score(eateries["e1"]) == pytest.approx(11 / 15)  # 4 min walk, cap 15
    assert walking_score(replace(eateries["e1"], walk_minutes=20)) == 0.0  # past the cap, never negative


def test_amenities_score(eateries):
    both = group_h()
    outlets_only = group_h(needs_table=False)
    nothing = group_h(needs_outlets=False, needs_table=False)
    assert amenities_score(eateries["e1"], both) == 0.5  # has tables, no outlets
    assert amenities_score(eateries["e5"], both) == 1.0
    assert amenities_score(eateries["e4"], both) == 0.0
    assert amenities_score(eateries["e1"], outlets_only) == 0.0
    assert amenities_score(eateries["e4"], nothing) == 1.0  # asked for nothing, nothing to miss


def test_variety_score(eateries):
    assert variety_score(eateries["e1"], group_h()) == 0.0
    assert variety_score(eateries["e2"], group_h()) == 1.0
    assert variety_score(eateries["e1"], group_h(yesterday_eatery_id=None)) == 1.0


# ---------- three plans scored by hand (numbers worked out on paper, not from the code) ----------
# Group H: budgets 150 / 100 / 100, break 60, needs outlets + table, ate at e1 yesterday.


def test_plan_1_e1_repeat_of_yesterday(eateries):
    s = score_plan(plan_all("e1", "d3", 40), eateries["e1"], group_h())
    assert s.terms == pytest.approx(
        {"walking": 0.733333, "amenities": 0.5, "affordability": 0.644444, "variety": 0.0}, abs=1e-6
    )
    assert s.total == pytest.approx(0.446111, abs=1e-6)


def test_plan_2_e5_has_every_amenity(eateries):
    s = score_plan(plan_all("e5", "d5", 85), eateries["e5"], group_h())
    assert s.terms == pytest.approx(
        {"walking": 0.466667, "amenities": 1.0, "affordability": 0.244444, "variety": 1.0}, abs=1e-6
    )
    assert s.total == pytest.approx(0.737778, abs=1e-6)


def test_plan_3_e4_close_but_no_amenities(eateries):
    s = score_plan(plan_all("e4", "d3", 20), eateries["e4"], group_h())
    assert s.terms == pytest.approx(
        {"walking": 0.8, "amenities": 0.0, "affordability": 0.822222, "variety": 1.0}, abs=1e-6
    )
    assert s.total == pytest.approx(0.662222, abs=1e-6)


def test_the_three_plans_rank_as_expected(eateries):
    totals = {
        e: score_plan(plan_all(e, d, p), eateries[e], group_h()).total
        for e, d, p in (("e1", "d3", 40), ("e5", "d5", 85), ("e4", "d3", 20))
    }
    assert totals["e5"] > totals["e4"] > totals["e1"]


# ---------- fairness mode and breakdown ----------


def test_worst_off_uses_the_poorest_member(eateries):
    cfg = FitnessConfig(fairness="worst_off")
    s = score_plan(plan_all("e5", "d5", 85), eateries["e5"], group_h(), cfg)
    assert s.terms["affordability"] == pytest.approx(0.15)  # Peer 1 keeps P15 of P100
    assert s.total == pytest.approx(0.728333, abs=1e-6)  # differs from the average-mode 0.737778


def test_breakdown_adds_up_and_stays_in_range(eateries):
    s = score_plan(plan_all("e5", "d5", 85), eateries["e5"], group_h())
    assert sum(s.contributions.values()) == pytest.approx(s.total)
    assert all(0.0 <= v <= 1.0 for v in s.terms.values())
    assert 0.0 <= s.total <= 1.0


# ---------- bad plans are refused, not silently scored ----------


def test_plan_for_a_different_eatery(eateries):
    with pytest.raises(ValueError, match="plan is for"):
        score_plan(plan_all("e1", "d3", 40), eateries["e5"], group_h())


def test_plan_missing_a_member(eateries):
    plan = Plan("e1", (Pick("Ejong", "d3", "dish", 40), Pick("Peer 1", "d3", "dish", 40)))
    with pytest.raises(ValueError, match="one pick per group member"):
        score_plan(plan, eateries["e1"], group_h())


def test_plan_over_budget(eateries):
    with pytest.raises(ValueError, match="not a valid plan"):
        score_plan(plan_all("e5", "d4", 95), eateries["e5"], group_h(members=(
            Member("Ejong", 150), Member("Peer 1", 90), Member("Peer 2", 100))))


def test_pick_validation():
    with pytest.raises(ValueError):
        Pick("A", "d1", "snack", 40)  # kind must be dish or platter
    with pytest.raises(ValueError):
        Pick("A", "d1", "dish", 0)
