import json

import pytest

from engine.data_loader import SAMPLE_PATH, DataError, load_eateries, parse_eateries
from engine.models import ALLERGEN_STATES, ALLERGENS, Group, Member


@pytest.fixture(scope="module")
def eateries():
    return load_eateries(SAMPLE_PATH)


@pytest.fixture
def raw():
    with open(SAMPLE_PATH, encoding="utf-8") as f:
        return json.load(f)


def problems_for(data):
    with pytest.raises(DataError) as exc:
        parse_eateries(data)
    return exc.value.problems


def by_id(eateries):
    return {e.id: e for e in eateries}


# ---------- the sample file itself ----------


def test_sample_loads_five_unique_eateries(eateries):
    assert [e.id for e in eateries] == ["e1", "e2", "e3", "e4", "e5"]


def test_sample_is_clearly_fake(eateries):
    for e in eateries:
        assert e.name.startswith("SAMPLE")
        for item in (*e.dishes, *e.platters):
            assert item.name.startswith("SAMPLE")


def test_total_minutes_formula(eateries):
    # 2 * walk + wait + eat
    assert {e.id: e.total_minutes for e in eateries} == {
        "e1": 31, "e2": 52, "e3": 37, "e4": 28, "e5": 44,
    }


def test_a_few_eateries_have_platters(eateries):
    assert {e.id for e in eateries if e.platters} == {"e2", "e3", "e5"}


def test_every_item_has_all_six_valid_allergen_tags(eateries):
    for e in eateries:
        for item in (*e.dishes, *e.platters):
            assert set(item.allergens) == set(ALLERGENS)
            assert set(item.allergens.values()) <= set(ALLERGEN_STATES)


def test_omitted_allergens_become_unknown_not_none(eateries):
    noodle_cup = next(d for d in by_id(eateries)["e4"].dishes if d.id == "d2")
    assert set(noodle_cup.allergens.values()) == {"unknown"}


# ---------- the sample is built to exercise step 3 cases; pin them ----------


def test_sample_covers_the_filter_cases(eateries):
    e = by_id(eateries)
    assert [x.id for x in eateries if not x.halal_signage_observed] == ["e3"]
    assert [x.id for x in eateries if x.total_minutes > 50] == ["e2"]  # too long for a 50-min break
    assert not any("unknown" in d.allergens.values() for d in e["e1"].dishes)  # fully tagged baseline
    assert any("unknown" in d.allergens.values() for d in e["e4"].dishes)  # unknown handling


def test_e5_only_affordable_at_p80_by_sharing(eateries):
    e5 = by_id(eateries)["e5"]
    assert min(d.price for d in e5.dishes) > 80
    assert e5.platters[0].share_price(4) == 80  # exactly the budget: tests the <= boundary


# ---------- platter pricing ----------


@pytest.mark.parametrize("sharers, expected", [(2, 160), (3, 107), (4, 80), (5, 64)])
def test_share_price_rounds_up(eateries, sharers, expected):
    assert by_id(eateries)["e5"].platters[0].share_price(sharers) == expected


@pytest.mark.parametrize("sharers", [1, 6])
def test_share_price_rejects_bad_sharer_counts(eateries, sharers):
    with pytest.raises(ValueError):
        by_id(eateries)["e5"].platters[0].share_price(sharers)


# ---------- bad data is rejected, with useful paths ----------


def test_bad_allergen_value(raw):
    raw["eateries"][0]["dishes"][0]["allergens"]["egg"] = "maybe"
    assert any("eateries[0].dishes[0].allergens.egg" in p for p in problems_for(raw))


def test_misspelled_allergen_name(raw):
    raw["eateries"][0]["dishes"][0]["allergens"]["shellfsh"] = "none"
    assert any("shellfsh" in p for p in problems_for(raw))


def test_unknown_field_is_a_typo_error(raw):
    raw["eateries"][1]["halal_signage"] = True
    assert any("eateries[1].halal_signage" in p for p in problems_for(raw))


def test_duplicate_id_across_dish_and_platter(raw):
    raw["eateries"][1]["platters"][0]["id"] = "d1"
    assert any("duplicate dish/platter id 'd1'" in p for p in problems_for(raw))


def test_duplicate_eatery_id(raw):
    raw["eateries"][1]["id"] = "e1"
    assert any("duplicate eatery id 'e1'" in p for p in problems_for(raw))


def test_platter_must_serve_at_least_two(raw):
    raw["eateries"][1]["platters"][0]["serves"] = 1
    assert any("platters[0].serves" in p for p in problems_for(raw))


@pytest.mark.parametrize("bad_price", [True, 0, -5, 55.5, "55"])
def test_bad_prices(raw, bad_price):
    raw["eateries"][0]["dishes"][0]["price"] = bad_price
    assert any("dishes[0].price" in p for p in problems_for(raw))


def test_bad_date_and_wrong_schema_version(raw):
    raw["schema_version"] = 2
    raw["eateries"][0]["last_verified"] = "12/01/2026"
    problems = problems_for(raw)
    assert any("schema_version" in p for p in problems)
    assert any("last_verified" in p for p in problems)


def test_eatery_needs_at_least_one_dish(raw):
    raw["eateries"][0]["dishes"] = []
    assert any("eateries[0].dishes" in p for p in problems_for(raw))


def test_reports_every_problem_at_once(raw):
    raw["eateries"][0]["walk_minutes"] = -1
    raw["eateries"][1]["has_outlets"] = "yes"
    raw["eateries"][2]["dishes"][0]["category"] = "pastry"
    assert len(problems_for(raw)) >= 3


def test_invalid_json_file_gives_data_error(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json", encoding="utf-8")
    with pytest.raises(DataError):
        load_eateries(bad)


# ---------- Member and Group follow contract.md ----------


def test_valid_group():
    g = Group(members=(Member("Ejong", 75), Member("Peer 1", 60, halal_required=True)), break_minutes=50)
    assert g.unknown_is_unsafe is True  # contract default


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "", "budget": 50},
        {"name": "x" * 31, "budget": 50},
        {"name": "A", "budget": 501},
        {"name": "A", "budget": -1},
        {"name": "A", "budget": True},
        {"name": "A", "budget": 50, "allergies": frozenset({"soy"})},
        {"name": "A", "budget": 50, "wants": frozenset({"brunch"})},
        {"name": "A", "budget": 50, "wants": frozenset({"drink"})},  # drinks can't be wanted
    ],
)
def test_member_validation(kwargs):
    with pytest.raises(ValueError):
        Member(**kwargs)


@pytest.mark.parametrize(
    "members, break_minutes",
    [
        ((Member("A", 50),), 50),  # 1 member
        (tuple(Member(f"M{i}", 50) for i in range(11)), 50),  # 11 members
        ((Member("A", 50), Member("a ", 60)), 50),  # duplicate name, case-insensitive
        ((Member("A", 50), Member("B", 50)), 9),  # break too short
        ((Member("A", 50), Member("B", 50)), 181),  # break too long
    ],
)
def test_group_validation(members, break_minutes):
    with pytest.raises(ValueError):
        Group(members=members, break_minutes=break_minutes)


# ---------- platter category ----------


def test_platters_have_a_category(eateries):
    cats = {e.id: [p.category for p in e.platters] for e in eateries if e.platters}
    assert cats == {"e2": ["noodles", "rice"], "e3": ["snack"], "e5": ["rice"]}


def test_platter_category_is_required(raw):
    del raw["eateries"][1]["platters"][0]["category"]
    assert any("eateries[1].platters[0].category: missing" in p for p in problems_for(raw))


def test_platter_category_must_be_known(raw):
    raw["eateries"][1]["platters"][0]["category"] = "pastry"
    assert any("platters[0].category" in p for p in problems_for(raw))
