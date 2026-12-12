import random
from dataclasses import replace

import pytest

from engine.baselines import brute_force, count_combinations, independent_best
from engine.data_loader import SAMPLE_PATH, load_eateries
from engine.hard_filter import check_eatery, group_can_share, hard_filter
from engine.models import WANT_TYPES, Group, Member


@pytest.fixture(scope="module")
def sample():
    return {e.id: e for e in load_eateries(SAMPLE_PATH)}


@pytest.fixture(scope="module")
def e5(sample):
    return sample["e5"]  # one platter: P320, serves 5, so P80 each at 4 sharers, P64 at 5


def team(*budgets, break_minutes=60):
    members = tuple(Member(f"M{i}", b) for i, b in enumerate(budgets, 1))
    return Group(members=members, break_minutes=break_minutes)


# ---------- the sharing rule, defined once ----------


def test_group_can_share_rule(e5):
    p = e5.platters[0]
    ok = {name: 80 for name in "ABCDEF"}
    assert group_can_share(p, list("ABCD"), ok)  # four pay P80
    assert group_can_share(p, list("ABCDE"), ok)  # five pay P64
    assert not group_can_share(p, ["A"], ok)  # needs at least two
    assert not group_can_share(p, list("ABCDEF"), ok)  # serves 5
    assert not group_can_share(p, list("ABC"), ok)  # three would pay P107
    assert not group_can_share(p, list("ABCD"), {**ok, "D": 79})  # D is P1 short


# ---------- platters are opt-in ----------


def test_off_by_default_and_on_when_asked(e5):
    group = team(80, 80, 80, 80)
    assert not brute_force([e5], group).found  # no single dish costs P80 or less
    result = brute_force([e5], group, allow_platters=True)
    assert result.found and result.evaluations == 1
    assert {(p.item_id, p.kind, p.paid) for p in result.plan.picks} == {("p1", "platter", 80)}


def test_three_people_cannot_afford_the_split(e5):
    group = team(80, 80, 80)  # three sharers would pay P107 each
    result = brute_force([e5], group, allow_platters=True)
    assert not result.found
    assert result.filter.checks[0].primary_reason.text == "M1 has no dish within P80 (cheapest option: P95)"


# ---------- who has to join whom ----------


def test_a_member_who_can_only_share_pulls_others_in(e5):
    group = Group(members=(Member("A", 80), Member("B", 150), Member("C", 150), Member("D", 150)), break_minutes=60)
    check = check_eatery(e5, group, allow_platters=True)
    assert check.valid
    assert check.options["A"] == () and [p.id for p in check.platter_options["A"]] == ["p1"]
    result = brute_force([e5], group, allow_platters=True)
    # A needs four sharers to pay P80, so B, C and D must join even though they could order alone
    assert {(p.kind, p.paid) for p in result.plan.picks} == {("platter", 80)}
    assert result.evaluations == 1


def test_no_valid_sharing_group_exists(e5):
    # A and B can only afford the platter, but C, D and E are allergic to the milk in it,
    # so at most two people could share it and they would pay P160 each.
    milk = frozenset({"milk"})
    group = Group(
        members=(
            Member("A", 80),
            Member("B", 80),
            Member("C", 150, allergies=milk),
            Member("D", 150, allergies=milk),
            Member("E", 150, allergies=milk),
        ),
        break_minutes=60,
    )
    check = check_eatery(e5, group, allow_platters=True)
    assert not check.valid
    assert check.primary_reason.cause == "sharing a platter"
    assert "A, B" in check.primary_reason.text
    assert not brute_force([e5], group, allow_platters=True).found


# ---------- platters follow the same hard rules as dishes ----------


def test_wants_applies_to_platters(sample):
    group = Group(
        members=(
            Member("A", 100, wants=frozenset({"meal"})),
            Member("B", 100, wants=frozenset({"snack"})),
            Member("C", 100),  # ticked nothing, so a meal
            Member("D", 100, wants=frozenset(WANT_TYPES)),  # ticked everything
        ),
        break_minutes=60,
    )
    check = check_eatery(sample["e3"], group, allow_platters=True)  # e3's platter is a snack platter
    assert check.platter_options["A"] == ()
    assert [p.id for p in check.platter_options["B"]] == ["p1"]
    assert check.platter_options["C"] == ()
    assert [p.id for p in check.platter_options["D"]] == ["p1"]


def test_unknown_allergen_on_a_platter_follows_the_group_setting(e5):
    p = e5.platters[0]
    vague = replace(e5, platters=(replace(p, allergens={**p.allergens, "gluten": "unknown"}),))

    def check(unsafe):
        members = (Member("A", 200, allergies=frozenset({"gluten"})), Member("B", 200))
        return check_eatery(vague, Group(members=members, break_minutes=60, unknown_is_unsafe=unsafe), allow_platters=True)

    assert check(True).platter_options["A"] == () and check(True).unknown_dropped >= 1
    assert [x.id for x in check(False).platter_options["A"]] == ["p1"]


# ---------- coupling: the reason the GA exists ----------


def test_five_share_the_platter_and_one_eats_alone(e5):
    group = team(*[100] * 6)
    assert count_combinations(hard_filter([e5], group, allow_platters=True)) == 2**6  # d4 or the platter
    result = brute_force([e5], group, allow_platters=True)
    assert sorted((p.kind, p.paid) for p in result.plan.picks) == [("dish", 95)] + [("platter", 64)] * 5
    # the shortcut cannot see this: everyone on the cheapest dish scores worse
    assert result.score.total > independent_best([e5], group).score.total


def test_without_platters_the_shortcut_is_exact(e5):
    group = team(*[100] * 6)
    off = brute_force([e5], group, allow_platters=False)
    assert off.plan == independent_best([e5], group).plan


# ---------- two independent implementations must agree ----------


def test_filter_and_brute_force_agree_on_who_can_share(e5):
    # The filter decides feasibility by depth-first search; brute force by enumerating every
    # combination. If they ever disagree, one of them is wrong.
    rng = random.Random(6)
    found = missing = 0
    for _ in range(200):
        members = tuple(Member(f"M{i}", rng.choice([64, 80, 90, 107, 150])) for i in range(rng.randint(2, 5)))
        group = Group(members=members, break_minutes=60)
        budgets = {m.name: m.budget for m in members}
        filtered = hard_filter([e5], group, allow_platters=True)
        result = brute_force([e5], group, allow_platters=True)
        assert filtered.has_plan == result.found
        if not result.found:
            missing += 1
            continue
        found += 1
        sharers = {}
        for pick in result.plan.picks:
            assert pick.paid <= budgets[pick.member]
            if pick.kind == "platter":
                sharers.setdefault(pick.item_id, []).append(pick)
        for picks in sharers.values():
            assert 2 <= len(picks) <= 5
            assert {p.paid for p in picks} == {-(-320 // len(picks))}  # price split, rounded up
    assert found >= 30 and missing >= 30  # both outcomes really happened
