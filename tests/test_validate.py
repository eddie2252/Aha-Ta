import random

import pytest

from engine.baselines import brute_force, independent_best
from engine.data_loader import SAMPLE_PATH, load_eateries
from engine.ga import GAConfig, run_ga
from engine.models import Group, Member, Pick, Plan
from engine.random_groups import random_group
from engine.validate import plan_violations


@pytest.fixture(scope="module")
def eateries():
    return load_eateries(SAMPLE_PATH)


def group(members, break_minutes=60, **kwargs):
    return Group(members=tuple(members), break_minutes=break_minutes, **kwargs)


def plan(eatery_id, *picks):
    return Plan(eatery_id, tuple(Pick(*p) for p in picks))


def dish(member, item_id, paid):
    return (member, item_id, "dish", paid)


def share(member, item_id, paid):
    return (member, item_id, "platter", paid)


A, B = Member("A", 200), Member("B", 200)


def test_a_good_plan_has_no_violations(eateries):
    assert plan_violations(plan("e1", dish("A", "d1", 55), dish("B", "d2", 60)), eateries, group([A, B])) == []


@pytest.mark.parametrize(
    "eatery_id, picks, g, fragment",
    [
        ("e1", [dish("A", "d1", 54), dish("B", "d2", 60)], group([A, B]), "pays P54 for a P55 dish"),
        ("e1", [dish("A", "d1", 55), dish("B", "d2", 60)], group([A, Member("B", 50)]), "with a budget of P50"),
        ("e1", [dish("A", "d1", 55), dish("B", "d2", 60)], group([A, B], break_minutes=30), "more than the 30-minute break"),
        ("e3", [dish("A", "d1", 45), dish("B", "d2", 40)], group([A, Member("B", 200, halal_required=True)]), "no halal signage"),
        ("e2", [dish("A", "d1", 85), dish("B", "d2", 75)], group([A, Member("B", 200, allergies=frozenset({"shellfish"}))]), "contains for shellfish"),
        ("e4", [dish("A", "d1", 35), dish("B", "d2", 30)], group([A, Member("B", 200, allergies=frozenset({"shellfish"}))]), "unknown for shellfish"),
        ("e1", [dish("A", "d4", 25), dish("B", "d1", 55)], group([A, B]), "a drink is never a valid pick"),
        ("e1", [dish("A", "d3", 40), dish("B", "d1", 55)], group([A, B]), "snack is not what they asked for"),
        ("e1", [dish("A", "d1", 55)], group([A, B]), "exactly one pick per member"),
        ("e1", [dish("A", "d9", 55), dish("B", "d1", 55)], group([A, B]), "is not a dish"),
        ("e9", [dish("A", "d1", 55), dish("B", "d1", 55)], group([A, B]), "does not exist"),
    ],
)
def test_each_rule_is_caught(eateries, eatery_id, picks, g, fragment):
    problems = plan_violations(plan(eatery_id, *picks), eateries, g)
    assert any(fragment in p for p in problems), problems


def test_unknown_allergen_is_fine_when_the_group_allows_it(eateries):
    g = group([A, Member("B", 200, allergies=frozenset({"shellfish"}))], unknown_is_unsafe=False)
    assert plan_violations(plan("e4", dish("A", "d1", 35), dish("B", "d2", 30)), eateries, g) == []


def test_ticked_wants_are_respected(eateries):
    g = group([Member("A", 200, wants=frozenset({"snack"})), B])
    assert plan_violations(plan("e1", dish("A", "d3", 40), dish("B", "d1", 55)), eateries, g) == []


def test_platter_rules(eateries):
    four = group([Member(f"M{i}", 100) for i in range(1, 5)])
    fine = plan("e5", *[share(f"M{i}", "p1", 80) for i in range(1, 5)])
    assert plan_violations(fine, eateries, four) == []

    wrong_price = plan("e5", *[share(f"M{i}", "p1", 79) for i in range(1, 5)])
    assert any("should be P80" in p for p in plan_violations(wrong_price, eateries, four))

    alone_on_it = plan("e5", share("M1", "p1", 320), dish("M2", "d4", 95), dish("M3", "d4", 95), dish("M4", "d4", 95))
    rich = group([Member("M1", 500)] + [Member(f"M{i}", 100) for i in range(2, 5)])
    assert any("1 sharers" in p for p in plan_violations(alone_on_it, eateries, rich))

    six = group([Member(f"M{i}", 100) for i in range(1, 7)])
    too_many = plan("e5", *[share(f"M{i}", "p1", 54) for i in range(1, 7)])
    assert any("6 sharers" in p for p in plan_violations(too_many, eateries, six))


# ---------- the success criterion: 0 violations across 500 random groups ----------


def _check_all(eateries, search, count, seed, allow_platters):
    rng = random.Random(seed)
    ids = [e.id for e in eateries]
    found = 0
    for _ in range(count):
        g = random_group(rng, ids, max_members=5)
        result = search(g, allow_platters)
        if result.found:
            found += 1
            assert plan_violations(result.plan, eateries, g) == [], (g, result.plan)
    assert found >= count // 4  # the groups really produced plans, not just "no valid plan"


@pytest.mark.parametrize("allow_platters", [False, True])
def test_brute_force_never_breaks_a_rule(eateries, allow_platters):
    _check_all(eateries, lambda g, ap: brute_force(eateries, g, allow_platters=ap), 500, 1, allow_platters)


def test_independent_best_never_breaks_a_rule(eateries):
    _check_all(eateries, lambda g, ap: independent_best(eateries, g), 500, 2, False)


@pytest.mark.parametrize("allow_platters", [False, True])
def test_the_ga_never_breaks_a_rule(eateries, allow_platters):
    fast = GAConfig(population=20, generations=20, patience=8, seed=3)
    _check_all(eateries, lambda g, ap: run_ga(eateries, g, ga_config=fast, allow_platters=ap), 500, 3, allow_platters)
