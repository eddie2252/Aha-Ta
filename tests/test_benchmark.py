import csv

import pytest

from engine import benchmark as b


@pytest.fixture(scope="module")
def tiny():
    sample, medium = b.sample_instances(4, 1), b.medium_instances(2, 2)
    rows = b.quality(sample, 2) + b.quality(medium, 3)
    return sample, medium, rows


def test_instances_are_seeded_and_solvable():
    a, again = b.sample_instances(5, 7), b.sample_instances(5, 7)
    assert [i.group for i in a] == [i.group for i in again]
    assert all(b.hard_filter(i.eateries, i.group, True).has_plan for i in a + b.medium_instances(3, 7))


def test_quality_rows_are_complete_and_clean(tiny):
    _, _, rows = tiny
    assert {r["method"] for r in rows} == set(b.METHOD_ORDER)
    assert all(r["violations"] == 0 for r in rows)  # the 0-violations criterion, on every run
    assert all(0 <= r["gap_pct"] <= 100 and r["found"] in (0, 1) for r in rows)
    assert all(r["reached_optimum"] == 1 for r in rows if r["method"] == "brute_force")


def test_summary_rates_are_proportions(tiny):
    _, _, rows = tiny
    for row in b.summarize(rows):
        assert 0 <= row["success_rate"] <= 1 and 0 <= row["found_rate"] <= 1


def test_a_run_never_beats_the_optimum(tiny):
    _, _, rows = tiny
    assert all(r["score"] <= r["optimum"] + 1e-6 for r in rows)


def test_scaling_rows(tmp_path):
    rows = b.scaling(1, 3)
    assert {r["method"] for r in rows} >= {"ga", "random_search", "hill_climb", "independent_best"}
    for r in rows:
        assert r["score"] <= r["best_known"] + 1e-6
        if r["method"] == "brute_force":
            assert r["best_known_is_exact"] == 1 and r["gap_pct"] == 0


def test_ablations_cover_the_plan(tiny):
    sample, medium, rows = tiny
    out = b.ablations(sample, medium, b.summarize(rows))
    assert {r["experiment"] for r in out} >= {
        "fairness_average_vs_worst_off", "platters_on_vs_off", "crossover_vs_mutation_only",
    }


def test_csv_round_trip(tmp_path, tiny):
    _, _, rows = tiny
    path = tmp_path / "runs.csv"
    b.write_csv(path, rows)
    with path.open(encoding="utf-8") as f:
        back = list(csv.DictReader(f))
    assert len(back) == len(rows) and back[0]["method"] == rows[0]["method"]


def test_compare_flags_a_clear_difference_and_a_tie():
    def runs(method, rates):
        return [
            {"class": "medium", "instance": f"i{i}", "method": method, "reached_optimum": hit}
            for i, rate in enumerate(rates)
            for hit in [1] * rate + [0] * (10 - rate)
        ]

    rows = runs("ga", [9] * 12) + runs("random_search", [2] * 12) + runs("hill_climb", [9] * 12)
    by = {r["ga_minus"]: r for r in b.compare(rows)}
    assert by["random_search"]["success_rate_diff"] == pytest.approx(0.7)
    assert by["random_search"]["ci95_low"] > 0  # clearly better
    assert by["hill_climb"]["success_rate_diff"] == 0 and by["hill_climb"]["ci95_low"] == 0 == by["hill_climb"]["ci95_high"]


def test_random_group_uses_supplied_budgets():
    import random

    from engine.random_groups import random_group

    g = random_group(random.Random(1), max_members=5, budgets=[37, 123])
    assert {m.budget for m in g.members} <= {37, 123}


def _import(tmp_path, overrides):
    import json
    import shutil

    from engine import import_csv

    (tmp_path / "data").mkdir()
    if overrides is not None:
        (tmp_path / "data" / "eatery_overrides.csv").write_text(overrides, encoding="utf-8")
    src = import_csv.Path(import_csv.__file__).resolve().parents[1] / "data" / "raw" / "all_eateries.csv"
    shutil.copy(src, tmp_path / "all.csv")
    import_csv.main([str(tmp_path / "all.csv"), "--root", str(tmp_path)])
    return {e["id"]: e for e in json.loads((tmp_path / "data" / "eateries.json").read_text(encoding="utf-8"))["eateries"]}


def test_eatery_override_applied_and_blank_cell_ignored(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    base = _import(tmp_path / "a", None)
    eid = next(iter(base))
    out = _import(tmp_path / "b", f"eatery_id,walk_minutes,wait_minutes,has_outlets\n{eid},7,,true\n")
    assert out[eid]["walk_minutes"] == 7 and out[eid]["has_outlets"] is True
    assert out[eid]["wait_minutes"] == base[eid]["wait_minutes"]  # blank cell keeps the Foodpanda value
    report = (tmp_path / "b" / "results" / "import_report.txt").read_text(encoding="utf-8")
    assert "2 fields overridden across 1 eateries" in report

@pytest.mark.parametrize("name", [
    "Lemon Zest",
    "Lychee Sparkle",
    "Blueberry Royale",
    "Imperial Strawberry",
])
def test_special_palapa_drink_classification(name):
    from engine.import_csv import base_category

    assert base_category(name, "SPECIAL PALAPA") == "drink"