from dataclasses import replace
from datetime import date

import pytest

from engine.data_loader import SAMPLE_PATH, load_eateries
from engine.hard_filter import check_eatery, hard_filter, is_meal
from engine.models import WANT_TYPES, Dish, Eatery, Group, Member

SHELLFISH = frozenset({"shellfish"})
ANYTHING = frozenset(WANT_TYPES)


@pytest.fixture(scope="module")
def eateries():
    return load_eateries(SAMPLE_PATH)


def group(members, break_minutes=50, **kwargs):
    return Group(members=tuple(members), break_minutes=break_minutes, **kwargs)


def group1():
    return group([
        Member("Ejong", 75),
        Member("Peer 1", 60, halal_required=True),
        Member("Peer 2", 55, allergies=SHELLFISH),
    ])


def group2():
    return group([
        Member("Ejong", 75),
        Member("Peer 1", 60, halal_required=True),
        Member("Peer 2", 25, allergies=SHELLFISH),
    ])


def checks_by_id(eateries, g):
    return {c.eatery.id: c for c in hard_filter(eateries, g).checks}


# ---------- group 1: one valid eatery, each other one out for a different reason ----------


def test_group1_only_e1_is_valid(eateries):
    result = hard_filter(eateries, group1())
    assert [c.eatery.id for c in result.valid_checks] == ["e1"]
    assert result.has_plan


def test_group1_reasons(eateries):
    c = checks_by_id(eateries, group1())
    assert c["e2"].primary_reason.text == "52 minutes is more than the 50-minute break"
    assert "No halal signage" in c["e3"].primary_reason.text and "Peer 1" in c["e3"].primary_reason.text
    assert c["e4"].primary_reason.text == (
        "Peer 2 has no dish free of shellfish (unknown allergen info counts as unsafe)"
    )
    assert c["e5"].primary_reason.cause == "Ejong's budget"


def test_e1_options_per_member(eateries):
    options = checks_by_id(eateries, group1())["e1"].options
    assert [d.id for d in options["Ejong"]] == ["d1", "d2", "d5"]  # <= 75, meals only (d3 snack, d4 drink)
    assert [d.id for d in options["Peer 1"]] == ["d1", "d2"]  # <= 60
    assert [d.id for d in options["Peer 2"]] == ["d1"]  # <= 55


# ---------- the no-drink-only rule ----------


def test_drinks_are_never_options(eateries):
    for check in hard_filter(eateries, group1()).checks:
        for dishes in check.options.values():
            assert all(is_meal(d) for d in dishes)


def test_cheap_water_does_not_rescue_an_eatery(eateries):
    # Without the rule, P15 bottled water at e4 would make P15 members "fine".
    g = group([Member("A", 15), Member("B", 15)])
    c = checks_by_id(eateries, g)["e4"]
    assert not c.valid
    assert c.primary_reason.text == "A has no dish within P15 (cheapest option: P30)"


def test_drink_only_menu_is_ruled_out():
    only_drinks = Eatery(
        id="x", name="Drinks only", walk_minutes=1, halal_signage_observed=True,
        has_tables=True, has_outlets=True, wait_minutes=1, eat_minutes=5,
        last_verified=date(2026, 12, 1),
        dishes=(Dish("d1", "tea", 20, "drink", {}),),
    )
    check = check_eatery(only_drinks, group([Member("A", 100), Member("B", 100)]))
    assert not check.valid
    assert any(r.cause == "drink-only menus" for r in check.reasons)


# ---------- boundaries and toggles ----------


def test_price_equal_to_budget_is_allowed(eateries):
    options = checks_by_id(eateries, group([Member("A", 55), Member("B", 55)]))["e1"].options
    assert "d1" in [d.id for d in options["A"]]  # d1 costs exactly P55


@pytest.mark.parametrize("break_minutes, valid", [(31, True), (30, False)])
def test_time_boundary_is_inclusive(eateries, break_minutes, valid):
    g = group([Member("A", 100), Member("B", 100)], break_minutes=break_minutes)
    assert checks_by_id(eateries, g)["e1"].valid is valid


def test_unknown_is_unsafe_toggle(eateries):
    g = group(group1().members, unknown_is_unsafe=False)
    assert [c.eatery.id for c in hard_filter(eateries, g).valid_checks] == ["e1", "e4"]


def test_contains_is_out_even_when_unknown_is_allowed(eateries):
    g = group(
        [Member("A", 100, allergies=frozenset({"peanuts"}), wants=ANYTHING), Member("B", 100)],
        unknown_is_unsafe=False,
    )
    options = checks_by_id(eateries, g)["e3"].options
    assert [d.id for d in options["A"]] == ["d3", "d5"]  # d1, d2 contain peanuts; d4 is a drink


def test_unknown_dropped_is_counted(eateries):
    assert checks_by_id(eateries, group1())["e4"].unknown_dropped == 2  # d1, d2 for Peer 2 (the bun is a snack)
    assert checks_by_id(eateries, group1())["e1"].unknown_dropped == 0


# ---------- group 2: no valid plan ----------


def test_group2_has_no_plan_and_names_the_limit(eateries):
    result = hard_filter(eateries, group2())
    assert not result.has_plan
    assert result.most_limiting == ("Peer 2's budget", 4)  # e1, e2, e3, e5


def test_most_limiting_is_none_when_everything_is_valid(eateries):
    g = group([Member("A", 500), Member("B", 500)], break_minutes=180)
    result = hard_filter(eateries[:1], g)
    assert result.has_plan and result.most_limiting is None


# ---------- platters are opt-in ----------


def test_platters_are_off_by_default(eateries):
    # e5's platter costs P80 each at 4 sharers, but the default filter only looks at single dishes.
    g = group([Member(f"M{i}", 80) for i in range(4)], break_minutes=60)
    c = checks_by_id(eateries, g)["e5"]
    assert not c.valid  # tests/test_platters.py covers allow_platters=True


# ---------- wants: each member's own meal / snack / dessert choice ----------


def test_wants_dessert_where_there_is_none(eateries):
    g = group([Member("A", 100, wants=frozenset({"dessert"})), Member("B", 100)])
    c = checks_by_id(eateries, g)["e1"]
    assert not c.valid
    assert c.primary_reason.text == "A wants dessert and there is none here"
    assert c.primary_reason.cause == "A's food choice"


def test_wants_limits_only_that_member(eateries):
    g = group([Member("A", 100, wants=frozenset({"snack"})), Member("B", 100)])
    options = checks_by_id(eateries, g)["e1"].options
    assert [d.id for d in options["A"]] == ["d3"]  # the only snack
    assert [d.id for d in options["B"]] == ["d1", "d2", "d5"]  # B ticked nothing, so only meals


def test_wants_can_combine_types(eateries):
    g = group([Member("A", 200, wants=frozenset({"meal", "dessert"})), Member("B", 200)], break_minutes=60)
    options = checks_by_id(eateries, g)["e5"].options
    assert [d.id for d in options["A"]] == ["d1", "d2", "d3", "d4", "d5"]  # meals plus the cake


def test_wanted_dessert_still_has_to_fit_the_budget(eateries):
    g = group([Member("A", 60, wants=frozenset({"dessert"})), Member("B", 200)], break_minutes=60)
    c = checks_by_id(eateries, g)["e5"]
    assert c.primary_reason.text == "A has no dish within P60 (cheapest option: P85)"


def test_wants_dessert_at_a_non_halal_eatery(eateries):
    g = group([Member("A", 60, wants=frozenset({"dessert"})), Member("B", 60)])
    options = checks_by_id(eateries, g)["e3"].options
    assert [d.name for d in options["A"]] == ["SAMPLE halo-halo"]


# ---------- the default: nothing ticked means a meal ----------


def test_default_wants_is_a_meal():
    assert Member("A", 50).effective_wants == frozenset({"meal"})
    assert Member("A", 50, wants=frozenset({"snack"})).effective_wants == frozenset({"snack"})


def test_default_never_offers_snacks_or_desserts(eateries):
    g = group([Member("A", 200), Member("B", 200)], break_minutes=90)
    for check in hard_filter(eateries, g).checks:
        for dishes in check.options.values():
            assert all(d.category in ("rice", "noodles") for d in dishes)


def test_ticking_all_three_means_anything_but_a_drink(eateries):
    g = group([Member("A", 200, wants=ANYTHING), Member("B", 200)], break_minutes=90)
    options = checks_by_id(eateries, g)["e5"].options
    assert [d.id for d in options["A"]] == ["d1", "d2", "d3", "d4", "d5"]  # meals plus the cake
    assert [d.id for d in options["B"]] == ["d1", "d2", "d3", "d4"]


def test_a_snack_only_eatery_says_the_meal_default_is_why(eateries):
    e1 = eateries[0]
    snacks_only = replace(e1, dishes=tuple(d for d in e1.dishes if d.category == "snack"))
    check = check_eatery(snacks_only, group([Member("A", 100), Member("B", 100)]))
    assert check.primary_reason.text == "A wants meal (the default) and there is none here"
