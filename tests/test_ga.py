import random

import pytest

from engine.baselines import brute_force
from engine.data_loader import SAMPLE_PATH, load_eateries
from engine.ga import GAConfig, GAResult, run_ga
from engine.models import Group, Member
from engine.random_groups import random_group
from engine.validate import plan_violations

SHELLFISH = frozenset({"shellfish"})
FAST = GAConfig(population=30, generations=40, patience=12, seed=1)  # for loops over many groups


@pytest.fixture(scope="module")
def eateries():
    return load_eateries(SAMPLE_PATH)


@pytest.fixture(scope="module")
def e5(eateries):
    return next(e for e in eateries if e.id == "e5")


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


def group_h():
    return Group(
        members=(Member("Ejong", 150), Member("Peer 1", 100), Member("Peer 2", 100)),
        break_minutes=60,
        needs_outlets=True,
        needs_table=True,
        yesterday_eatery_id="e1",
    )


def picks(result):
    return {p.member: (p.item_id, p.paid) for p in result.plan.picks}


# ---------- config ----------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"population": 1},
        {"population": 10, "elitism": 10},
        {"tournament": 0},
        {"generations": 0},
        {"crossover_rate": 1.5},
        {"mutation_rate": -0.1},
        {"patience": 0},
    ],
)
def test_bad_ga_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        GAConfig(**kwargs)


def test_defaults_are_the_plans_starting_settings():
    c = GAConfig()
    assert (c.population, c.generations, c.tournament, c.crossover_rate, c.mutation_rate, c.elitism) == (
        50, 100, 3, 0.8, 0.1, 2,
    )


# ---------- known answers (same as brute force, worked out earlier) ----------


def test_group1(eateries):
    result = run_ga(eateries, group1())
    assert isinstance(result, GAResult) and result.found and not result.failed
    assert result.plan.eatery_id == "e1"
    assert picks(result) == {"Ejong": ("d1", 55), "Peer 1": ("d1", 55), "Peer 2": ("d1", 55)}


def test_group_h(eateries):
    result = run_ga(eateries, group_h())
    assert result.plan.eatery_id == "e3"
    assert picks(result) == {"Ejong": ("d2", 40), "Peer 1": ("d2", 40), "Peer 2": ("d2", 40)}


def test_no_valid_plan_is_not_a_failure(eateries):
    result = run_ga(eateries, group2())
    assert not result.found and not result.failed
    assert result.evaluations == 0 and result.history == ()
    assert result.filter.most_limiting == ("Peer 2's budget", 4)


# ---------- behaviour of the run itself ----------


def test_same_seed_same_run(eateries):
    a = run_ga(eateries, group_h(), ga_config=GAConfig(seed=7))
    b = run_ga(eateries, group_h(), ga_config=GAConfig(seed=7))
    assert (a.plan, a.history, a.evaluations) == (b.plan, b.history, b.evaluations)


def test_history_never_gets_worse(eateries):
    result = run_ga(eateries, group_h(), ga_config=GAConfig(generations=30, seed=2))
    assert len(result.history) == 31  # the start plus 30 generations
    assert all(later >= earlier for earlier, later in zip(result.history, result.history[1:]))
    assert result.history[-1] == pytest.approx(result.score.total)


def test_patience_stops_early(eateries):
    result = run_ga(eateries, group1(), ga_config=GAConfig(generations=100, patience=5, seed=2))
    assert len(result.history) < 101


def test_plans_are_cached(eateries):
    # Group 1 has only 24 distinct plans, however many individuals the GA creates.
    result = run_ga(eateries, group1(), ga_config=GAConfig(seed=4))
    assert 1 <= result.evaluations <= 24


# ---------- agreement with the exact answer ----------


def _compare(eateries, make_config, groups, allow_platters, pool=None):
    exact_matches = checked = 0
    for g in groups:
        es = pool or eateries
        bf = brute_force(es, g, allow_platters=allow_platters)
        ga = run_ga(es, g, ga_config=make_config(), allow_platters=allow_platters)
        assert ga.found == bf.found and not ga.failed
        if not bf.found:
            continue
        checked += 1
        assert plan_violations(ga.plan, es, g) == []
        assert ga.score.total <= bf.score.total + 1e-9  # can never beat the true optimum
        exact_matches += abs(ga.score.total - bf.score.total) < 1e-9
    return exact_matches, checked


def _random_groups(eateries, seed, n, max_members=4):
    rng = random.Random(seed)
    ids = [e.id for e in eateries]
    return [random_group(rng, ids, max_members=max_members) for _ in range(n)]


def test_matches_brute_force_on_random_groups(eateries):
    matches, checked = _compare(eateries, lambda: FAST, _random_groups(eateries, 171, 120), False)
    assert checked >= 40
    assert matches / checked >= 0.95


def test_mutation_only_still_works(eateries):
    mutation_only = lambda: GAConfig(population=30, generations=40, patience=12, crossover_rate=0.0, seed=1)
    matches, checked = _compare(eateries, mutation_only, _random_groups(eateries, 172, 80), False)
    assert checked >= 25
    assert matches / checked >= 0.9


# ---------- platters ----------


def _platter_groups(seed, n):
    rng = random.Random(seed)
    return [
        Group(
            members=tuple(Member(f"M{i}", rng.choice([64, 80, 90, 107, 150])) for i in range(rng.randint(2, 5))),
            break_minutes=60,
        )
        for _ in range(n)
    ]


def test_matches_brute_force_when_members_share_platters(eateries, e5):
    matches, checked = _compare(eateries, lambda: FAST, _platter_groups(6, 120), True, pool=[e5])
    assert checked >= 30
    assert matches / checked >= 0.95


def test_finds_the_mixed_plan(e5):
    group = Group(members=tuple(Member(f"M{i}", 100) for i in range(1, 7)), break_minutes=60)
    result = run_ga([e5], group, ga_config=GAConfig(seed=5), allow_platters=True)
    assert sorted((p.kind, p.paid) for p in result.plan.picks) == [("dish", 95)] + [("platter", 64)] * 5
    assert result.score.total == pytest.approx(brute_force([e5], group, allow_platters=True).score.total)


@pytest.mark.parametrize("seed", range(10))
def test_regroups_members_who_can_only_afford_one_platter(eateries, seed):
    # Four people with P60 can only eat Eatery B's rice platter, and only if all four share it.
    # A random start splits them across the two platters, so repair has to regroup them.
    e2 = next(e for e in eateries if e.id == "e2")
    group = Group(members=tuple(Member(f"M{i}", 60) for i in range(1, 5)), break_minutes=60)
    result = run_ga([e2], group, ga_config=GAConfig(seed=seed), allow_platters=True)
    assert result.found
    assert {(p.item_id, p.paid) for p in result.plan.picks} == {("p2", 60)}
