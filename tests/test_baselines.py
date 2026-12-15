import random

import pytest

from engine.baselines import (
    TooManyCombinations,
    brute_force,
    count_combinations,
    independent_best,
)
from engine.data_loader import SAMPLE_PATH, load_eateries
from engine.fitness import FitnessConfig
from engine.hard_filter import hard_filter
from engine.models import Group, Member
from engine.random_groups import random_group

SHELLFISH = frozenset({"shellfish"})


@pytest.fixture(scope="module")
def eateries():
    return load_eateries(SAMPLE_PATH)


def group1():
    return Group(
        members=(
            Member("Ejong", 75),
            Member("Peer 1", 60, halal_required=True),
            Member("Peer 2", 55, allergies=SHELLFISH),
        ),
        break_minutes=50,
    )


def group2():  # no valid plan: Peer 2 has P25
    return Group(
        members=(
            Member("Ejong", 75),
            Member("Peer 1", 60, halal_required=True),
            Member("Peer 2", 25, allergies=SHELLFISH),
        ),
        break_minutes=50,
    )


def group_h():
    return Group(
        members=(Member("Ejong", 150), Member("Peer 1", 100), Member("Peer 2", 100)),
        break_minutes=60,
        needs_outlets=True,
        yesterday_eatery_id="e1",
    )


def picks(result):
    return {p.member: (p.item_id, p.paid) for p in result.plan.picks}


# ---------- known answers (worked out by hand) ----------


def test_group1_best_plan_is_e1_with_everyone_on_the_cheapest_dish(eateries):
    result = brute_force(eateries, group1())
    assert result.plan.eatery_id == "e1"
    assert picks(result) == {"Ejong": ("d1", 55), "Peer 1": ("d1", 55), "Peer 2": ("d1", 55)}


def test_group_h_best_plan_is_e3(eateries):
    # e3 wins on the sample: close enough, has tables and outlets, and its P40 noodles are the cheapest meal.
    result = brute_force(eateries, group_h())
    assert result.plan.eatery_id == "e3"
    assert picks(result) == {"Ejong": ("d2", 40), "Peer 1": ("d2", 40), "Peer 2": ("d2", 40)}


def test_brute_force_counts_every_combination(eateries):
    result = brute_force(eateries, group1())
    assert result.evaluations == 3 * 2 * 1  # e1 is the only valid eatery: 3 x 2 x 1 meal options
    assert result.evaluations == count_combinations(hard_filter(eateries, group1()))


def test_no_valid_plan_gives_reasons_and_scores_nothing(eateries):
    for search in (brute_force, independent_best):
        result = search(eateries, group2())
        assert not result.found
        assert result.plan is None and result.score is None
        assert result.evaluations == 0
        assert result.filter.most_limiting == ("Peer 2's budget", 4)


# ---------- the shortcut agrees with brute force ----------


@pytest.mark.parametrize("fairness", ["average", "worst_off"])
def test_independent_best_matches_brute_force_on_random_groups(eateries, fairness):
    config = FitnessConfig(fairness=fairness)
    rng = random.Random(171)
    ids = [e.id for e in eateries]
    found = missing = 0
    for _ in range(150):
        group = random_group(rng, ids)
        bf = brute_force(eateries, group, config)
        ib = independent_best(eateries, group, config)
        assert bf.found == ib.found
        if bf.found:
            found += 1
            assert ib.score.total == pytest.approx(bf.score.total, abs=1e-12)
            assert ib.plan == bf.plan  # same plan, thanks to the tie-break rule
            assert ib.evaluations == len(bf.filter.valid_checks)
        else:
            missing += 1
    # the comparison is only meaningful if both outcomes were really exercised
    assert found >= 40 and missing >= 10


# ---------- tie-breaking ----------


def test_worst_off_gives_non_binding_members_their_cheapest_dish(eateries):
    # Peer 1 is the poorest relative to budget, so only their pick moves the worst-off score.
    # Without the cheaper-plan tie-break, Ejong could be handed the first (pricier) dish.
    group = Group(members=(Member("Ejong", 500), Member("Peer 1", 60)), break_minutes=60)
    config = FitnessConfig(fairness="worst_off")
    bf = brute_force(eateries, group, config)
    assert picks(bf)["Ejong"][1] == picks(independent_best(eateries, group, config))["Ejong"][1]
    assert bf.plan.eatery_id == "e4"  # closest eatery; its P30 noodle cup is the cheapest meal for both
    assert picks(bf) == {"Ejong": ("d2", 30), "Peer 1": ("d2", 30)}


# ---------- the cap ----------


def test_brute_force_refuses_a_huge_search(eateries):
    group = Group(members=tuple(Member(f"M{i}", 500) for i in range(10)), break_minutes=180)
    with pytest.raises(TooManyCombinations, match="combinations is more than the cap"):
        brute_force(eateries, group)


def test_the_cap_can_be_raised_on_purpose(eateries):
    group = Group(members=tuple(Member(f"M{i}", 500) for i in range(3)), break_minutes=180)
    with pytest.raises(TooManyCombinations):
        brute_force(eateries, group, max_combinations=10)
    assert brute_force(eateries, group, max_combinations=10_000).found


@pytest.mark.parametrize("fairness", ["average", "worst_off"])
def test_independent_best_with_spend_target(eateries, fairness):
    config = FitnessConfig(
        fairness=fairness,
        spend_target=0.85,
    )

    rng = random.Random(171)
    ids = [e.id for e in eateries]
    found = 0

    for _ in range(150):
        group = random_group(rng, ids)

        bf = brute_force(eateries, group, config)
        ib = independent_best(eateries, group, config)

        assert bf.found == ib.found

        if bf.found:
            found += 1
            assert ib.score.total == pytest.approx(
                bf.score.total, abs=1e-12
            )
            assert ib.evaluations == len(bf.filter.valid_checks)

    assert found >= 40