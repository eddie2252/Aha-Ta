import random

import pytest

from engine.baselines import brute_force
from engine.data_loader import SAMPLE_PATH, load_eateries
from engine.heuristics import hill_climb, random_search
from engine.models import Group, Member
from engine.random_groups import random_group
from engine.validate import plan_violations

SHELLFISH = frozenset({"shellfish"})
METHODS = [random_search, hill_climb]


@pytest.fixture(scope="module")
def eateries():
    return load_eateries(SAMPLE_PATH)


def group1():
    return Group(
        members=(Member("Ejong", 75), Member("Peer 1", 60, halal_required=True), Member("Peer 2", 55, allergies=SHELLFISH)),
        break_minutes=50,
    )


def group2():  # no valid plan
    return Group(
        members=(Member("Ejong", 75), Member("Peer 1", 60, halal_required=True), Member("Peer 2", 25, allergies=SHELLFISH)),
        break_minutes=50,
    )


@pytest.mark.parametrize("search", METHODS)
def test_finds_the_known_answer(eateries, search):
    result = search(eateries, group1(), budget=500, seed=1)
    assert result.found and result.plan.eatery_id == "e1"
    assert {p.paid for p in result.plan.picks} == {55}  # everyone on the P55 rice meal


@pytest.mark.parametrize("search", METHODS)
def test_no_valid_plan_scores_nothing(eateries, search):
    result = search(eateries, group2(), budget=500, seed=1)
    assert not result.found and result.evaluations == 0


@pytest.mark.parametrize("search", METHODS)
def test_same_seed_same_result(eateries, search):
    a = search(eateries, group1(), budget=200, seed=9)
    b = search(eateries, group1(), budget=200, seed=9)
    assert (a.plan, a.evaluations) == (b.plan, b.evaluations)


@pytest.mark.parametrize("search", METHODS)
def test_budget_is_a_ceiling(eateries, search):
    result = search(eateries, group1(), budget=10, seed=2)
    assert result.evaluations <= 10


@pytest.mark.parametrize("search", METHODS)
def test_never_breaks_a_rule_and_never_beats_the_optimum(eateries, search):
    rng = random.Random(171)
    ids = [e.id for e in eateries]
    for _ in range(60):
        g = random_group(rng, ids, max_members=5)
        exact = brute_force(eateries, g, allow_platters=True)
        result = search(eateries, g, budget=300, seed=3, allow_platters=True)
        assert result.found == exact.found
        if result.found:
            assert plan_violations(result.plan, eateries, g) == []
            assert result.score.total <= exact.score.total + 1e-9
