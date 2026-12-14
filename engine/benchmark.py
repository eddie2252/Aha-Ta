"""Benchmarks for the GA against the baselines (plan.md step 7 and section 13).

Reproduce everything with:
    python -m engine.benchmark            # quick, about a minute
    python -m engine.benchmark --full     # more instances and seeds, a few minutes

All data is fake: data/eateries.sample.json plus the seeded generator in synthetic.py.
Every instance and every run is seeded, so the CSVs in results/ reproduce exactly
(except the runtime columns, which depend on the machine).

Fairness: in every run, random_search and hill_climb are given as many distinct plans
as the GA scored in the same run (same instance, same seed), so the comparison is at
equal evaluations, not equal settings. "Success" means a run reached the brute-force
optimum; "gap" is how far below the optimum its score was, in percent. Brute force is
the reference, so it is only used where it is tractable. The medium instances are run
twice: with the plan's GA settings, and with a deliberately small GA (GA_SMALL).
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from .baselines import brute_force, count_combinations, independent_best
from .data_loader import REAL_PATH, SAMPLE_PATH, load_eateries
from .fitness import APP_FITNESS, DEFAULT_CONFIG, FitnessConfig
from .ga import GAConfig, run_ga
from .hard_filter import hard_filter
from .heuristics import hill_climb, random_search
from .models import Group
from .random_groups import random_group
from .synthetic import random_eateries, scale_group
from .validate import plan_violations

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

GA_SMALL = GAConfig(population=20, generations=30)  # a deliberately small GA, to see how methods cope
MAX_COMBOS = 1_000_000  # brute force limit for the quality experiment
SCALE_BRUTE_FORCE_CAP = 300_000  # brute force is skipped above this in the scaling experiment
SCALE_CONFIGS = [(5, 5, 3), (5, 6, 6), (10, 6, 6), (10, 8, 8), (20, 8, 8), (20, 8, 10)]  # eateries, dishes, members

NO_YESTERDAY = FitnessConfig(walking=0.50, amenities=0.35, affordability=0.15, variety=0.0)
WORST_OFF = FitnessConfig(fairness="worst_off")
BUDGETS_PATH = REAL_PATH.parent / "survey_budgets.csv"  # one `budget` column, whole pesos
# Weight sets for the sensitivity run, each summing to 1, on top of the app's spend_target.
SENSITIVITY = {
    "walking_heavy": replace(APP_FITNESS, walking=0.60, amenities=0.10, affordability=0.20, variety=0.10),
    "price_heavy": replace(APP_FITNESS, walking=0.15, amenities=0.10, affordability=0.65, variety=0.10),
    "variety_off": replace(APP_FITNESS, walking=0.375, amenities=0.25, affordability=0.375, variety=0.0),
}

EXACT = ("brute_force", "independent_best")
STOCHASTIC = ("random_search", "hill_climb", "ga", "ga_mutation_only")
METHOD_ORDER = EXACT + STOCHASTIC


@dataclass(frozen=True)
class Instance:
    klass: str  # "sample" (the 5 fake eateries) or "medium" (synthetic, brute force still tractable)
    name: str
    eateries: list
    group: Group
    allow_platters: bool = True


def sample_instances(count: int, seed: int) -> list[Instance]:
    eateries = load_eateries(SAMPLE_PATH)
    ids = [e.id for e in eateries]
    rng = random.Random(seed)
    out: list[Instance] = []
    while len(out) < count:
        group = random_group(rng, ids, max_members=5)
        if hard_filter(eateries, group, True).has_plan:
            out.append(Instance("sample", f"sample-{len(out) + 1}", eateries, group))
    return out


def synthetic_instance(rng: random.Random, eateries: int, dishes: int, members: int, klass: str, name: str) -> Instance:
    while True:
        es = random_eateries(rng, eateries, dishes=dishes, platters=1)
        group = scale_group(rng, members, [e.id for e in es])
        if hard_filter(es, group, True).has_plan:
            return Instance(klass, name, es, group)


def medium_instances(count: int, seed: int) -> list[Instance]:
    rng = random.Random(seed)
    return [synthetic_instance(rng, 5, 6, 6, "medium", f"medium-{i + 1}") for i in range(count)]

def real_instances(count: int, seed: int) -> list[Instance]:
    eateries = load_eateries(REAL_PATH)
    ids = [e.id for e in eateries]
    rng = random.Random(seed)
    budgets = None
    if BUDGETS_PATH.exists():  # shortcut: no validation here, a bad budget fails in Member; upgrade if the survey file is hand-edited
        with BUDGETS_PATH.open(encoding="utf-8-sig", newline="") as f:
            budgets = [int(r["budget"]) for r in csv.DictReader(f) if r["budget"].strip()]
    out: list[Instance] = []
    while len(out) < count:
        group = random_group(rng, ids, max_members=5, budgets=budgets)
        filtered = hard_filter(eateries, group, True)
        if filtered.has_plan and count_combinations(filtered) <= MAX_COMBOS:
            out.append(Instance("real", f"real-{len(out) + 1}", eateries, group))
    return out


# ---------- running one method ----------


def run_method(method: str, inst: Instance, fitness: FitnessConfig, seed: int, ga_config: GAConfig = GAConfig(), budget: int = 500):
    es, g, platters = inst.eateries, inst.group, inst.allow_platters
    if method == "brute_force":
        return brute_force(es, g, fitness, MAX_COMBOS, platters)
    if method == "independent_best":
        return independent_best(es, g, fitness)
    if method == "random_search":
        return random_search(es, g, fitness, budget, seed, platters)
    if method == "hill_climb":
        return hill_climb(es, g, fitness, budget, seed, platters)
    if method == "ga":
        return run_ga(es, g, fitness, replace(ga_config, seed=seed), platters)
    if method == "ga_mutation_only":
        return run_ga(es, g, fitness, replace(ga_config, seed=seed, crossover_rate=0.0), platters)
    raise ValueError(method)


def _timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


# ---------- experiment 1: quality and success rate ----------


def quality(
    instances: list[Instance],
    seeds: int,
    fitness: FitnessConfig = DEFAULT_CONFIG,
    ga_config: GAConfig = GAConfig(),
    label: str | None = None,
) -> list[dict]:
    rows = []
    for inst in instances:
        exact, seconds = _timed(lambda: run_method("brute_force", inst, fitness, 0))
        optimum = exact.score.total

        def add(method, seed, result, secs):
            found = result.found
            score = result.score.total if found else 0.0
            rows.append(
                {
                    "class": label or inst.klass,
                    "instance": inst.name,
                    "method": method,
                    "seed": seed,
                    "found": int(found),
                    "score": round(score, 6),
                    "optimum": round(optimum, 6),
                    "gap_pct": round(max(0.0, (optimum - score) / optimum * 100), 4),
                    "reached_optimum": int(found and score >= optimum - 1e-9),
                    "evaluations": result.evaluations,
                    "seconds": round(secs, 5),
                    "violations": len(plan_violations(result.plan, inst.eateries, inst.group)) if found else 0,
                }
            )

        add("brute_force", 0, exact, seconds)
        result, seconds = _timed(lambda: run_method("independent_best", inst, fitness, 0))
        add("independent_best", 0, result, seconds)
        for seed in range(seeds):
            ga, seconds = _timed(lambda: run_method("ga", inst, fitness, seed, ga_config))
            add("ga", seed, ga, seconds)
            budget = max(ga.evaluations, 1)  # equal evaluations: the same number of distinct plans as the GA scored
            for method in ("random_search", "hill_climb"):
                result, seconds = _timed(lambda: run_method(method, inst, fitness, seed, ga_config, budget))
                add(method, seed, result, seconds)
            result, seconds = _timed(lambda: run_method("ga_mutation_only", inst, fitness, seed, ga_config))
            add("ga_mutation_only", seed, result, seconds)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for klass in sorted({r["class"] for r in rows}):
        for method in METHOD_ORDER:
            rs = [r for r in rows if r["class"] == klass and r["method"] == method]
            if not rs:
                continue
            out.append(
                {
                    "class": klass,
                    "method": method,
                    "runs": len(rs),
                    "found_rate": round(statistics.mean(r["found"] for r in rs), 4),
                    "mean_fitness": round(statistics.mean(r["score"] for r in rs), 4),
                    "mean_gap_pct": round(statistics.mean(r["gap_pct"] for r in rs), 3),
                    "success_rate": round(statistics.mean(r["reached_optimum"] for r in rs), 4),
                    "mean_evaluations": round(statistics.mean(r["evaluations"] for r in rs), 1),
                    "mean_ms": round(statistics.mean(r["seconds"] for r in rs) * 1000, 2),
                    "violations": sum(r["violations"] for r in rs),
                }
            )
    return out


COMPARE_AGAINST = ("hill_climb", "random_search", "ga_mutation_only", "independent_best")


def compare(rows: list[dict], resamples: int = 2000, seed: int = 171) -> list[dict]:
    """GA minus each other method, in success rate, with a paired bootstrap 95% interval.

    Paired = per instance: each instance gives one number (the method's success rate over its seeds),
    and instances are resampled, because the instances (not the seeds) are the independent units.
    An interval that contains 0 is no evidence that the two methods differ."""
    rng = random.Random(seed)
    out = []
    for klass in sorted({r["class"] for r in rows}):
        rate: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r["class"] == klass:
                rate[r["method"]][r["instance"]].append(r["reached_optimum"])
        if "ga" not in rate:
            continue
        for other in COMPARE_AGAINST:
            common = sorted(set(rate["ga"]) & set(rate[other]))
            if not common:
                continue
            diffs = [statistics.mean(rate["ga"][i]) - statistics.mean(rate[other][i]) for i in common]
            means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(resamples))
            out.append(
                {
                    "class": klass,
                    "ga_minus": other,
                    "success_rate_diff": round(statistics.mean(diffs), 4),
                    "ci95_low": round(means[int(0.025 * resamples)], 4),
                    "ci95_high": round(means[int(0.975 * resamples) - 1], 4),
                    "instances": len(common),
                }
            )
    return out


# ---------- experiment 2: how runtime grows ----------


def scaling(per_config: int, seed: int) -> list[dict]:
    rows = []
    for eateries, dishes, members in SCALE_CONFIGS:
        rng = random.Random(seed * 100_000 + eateries * 1000 + dishes * 10 + members)
        for rep in range(per_config):
            inst = synthetic_instance(rng, eateries, dishes, members, "scale", f"{eateries}x{dishes}x{members}-{rep + 1}")
            combos = count_combinations(hard_filter(inst.eateries, inst.group, True))
            results = {}
            ga, secs = _timed(lambda: run_ga(inst.eateries, inst.group, DEFAULT_CONFIG, GAConfig(seed=rep), True))
            results["ga"] = (ga, secs)
            budget = max(ga.evaluations, 1)  # same number of distinct plans as the GA used
            results["random_search"] = _timed(lambda: random_search(inst.eateries, inst.group, DEFAULT_CONFIG, budget, rep, True))
            results["hill_climb"] = _timed(lambda: hill_climb(inst.eateries, inst.group, DEFAULT_CONFIG, budget, rep, True))
            results["independent_best"] = _timed(lambda: independent_best(inst.eateries, inst.group, DEFAULT_CONFIG))
            if combos <= SCALE_BRUTE_FORCE_CAP:
                results["brute_force"] = _timed(
                    lambda: brute_force(inst.eateries, inst.group, DEFAULT_CONFIG, SCALE_BRUTE_FORCE_CAP, True)
                )
            scores = {m: (r.score.total if r.found else 0.0) for m, (r, _) in results.items()}
            best_known = max(scores.values())
            for method in METHOD_ORDER:
                if method not in results:
                    continue
                result, secs = results[method]
                rows.append(
                    {
                        "eateries": eateries,
                        "dishes": dishes,
                        "members": members,
                        "instance": inst.name,
                        "combinations": combos,
                        "method": method,
                        "found": int(result.found),
                        "score": round(scores[method], 6),
                        "best_known": round(best_known, 6),
                        "best_known_is_exact": int("brute_force" in results),
                        "gap_pct": round((best_known - scores[method]) / best_known * 100, 4) if best_known else 0.0,
                        "evaluations": result.evaluations,
                        "seconds": round(secs, 5),
                    }
                )
    return rows


# ---------- experiment 3: the ablations from plan.md section 13 ----------


def ablations(sample: list[Instance], medium: list[Instance], quality_summary: list[dict], real: list[Instance] = (),)-> list[dict]:
    rows = []

    def add(experiment, variant, metric, value, n):
        rows.append({"experiment": experiment, "variant": variant, "metric": metric, "value": round(value, 4), "n": n})

    def best(inst, fitness=DEFAULT_CONFIG, platters=True):
        return brute_force(inst.eateries, inst.group, fitness, MAX_COMBOS, platters)

    # average vs worst-off: do they ever recommend something different?
    eatery_differs = picks_differ = 0
    for inst in sample:
        a, w = best(inst), best(inst, WORST_OFF)
        eatery_differs += a.plan.eatery_id != w.plan.eatery_id
        picks_differ += {(p.member, p.item_id) for p in a.plan.picks} != {(p.member, p.item_id) for p in w.plan.picks}
    n = len(sample)
    add("fairness_average_vs_worst_off", "sample", "different_eatery_pct", eatery_differs / n * 100, n)
    add("fairness_average_vs_worst_off", "sample", "different_picks_pct", picks_differ / n * 100, n)

    # with vs without the yesterday's-meal term (only groups that named a yesterday eatery)
    named = [i for i in sample if i.group.yesterday_eatery_id]
    if named:
        changed = repeats = 0
        for inst in named:
            with_term, without = best(inst), best(inst, NO_YESTERDAY)
            changed += with_term.plan.eatery_id != without.plan.eatery_id
            repeats += without.plan.eatery_id == inst.group.yesterday_eatery_id
        add("yesterday_term", "sample", "eatery_changes_with_term_pct", changed / len(named) * 100, len(named))
        add("yesterday_term", "sample", "repeats_yesterday_without_term_pct", repeats / len(named) * 100, len(named))

    # platters off vs on
    for label, instances in [("sample", sample), ("medium", medium)] + ([("real", real)] if real else []):
        only_with = better = shortcut_exact = both = 0
        gains = []
        for inst in instances:
            on, off = best(inst), best(inst, platters=False)
            shortcut = independent_best(inst.eateries, inst.group)
            if not off.found:
                only_with += 1
            else:
                both += 1
                if on.score.total > off.score.total + 1e-9:
                    better += 1
                    gains.append((on.score.total - off.score.total) / off.score.total * 100)
            shortcut_exact += shortcut.found and shortcut.score.total >= on.score.total - 1e-9
        n = len(instances)
        add("platters_on_vs_off", label, "feasible_only_with_platters_pct", only_with / n * 100, n)
        add("platters_on_vs_off", label, "platters_raise_the_score_pct", better / max(both, 1) * 100, both)
        add("platters_on_vs_off", label, "mean_score_gain_when_raised_pct", statistics.mean(gains) if gains else 0.0, len(gains))
        add("platters_on_vs_off", label, "shortcut_still_optimal_pct", shortcut_exact / n * 100, n)

    # crossover vs mutation-only (read from the quality experiment, same instances and seeds)
    for row in quality_summary:
        if row["method"] in ("ga", "ga_mutation_only"):
            add("crossover_vs_mutation_only", f'{row["class"]}:{row["method"]}', "success_rate", row["success_rate"], row["runs"])
            add("crossover_vs_mutation_only", f'{row["class"]}:{row["method"]}', "mean_gap_pct", row["mean_gap_pct"], row["runs"])
    return rows


# ---------- output ----------


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _print_table(title: str, rows: list[dict], columns: list[str]) -> None:
    print(title)
    widths = [max(len(c), *(len(str(r[c])) for r in rows)) for c in columns]
    print("  " + "  ".join(c.ljust(w) for c, w in zip(columns, widths)))
    for r in rows:
        print("  " + "  ".join(str(r[c]).ljust(w) for c, w in zip(columns, widths)))
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Ahata benchmarks.")
    parser.add_argument("--full", action="store_true", help="more instances and seeds")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR, help="where to write the CSVs")
    parser.add_argument("--seed", type=int, default=171)
    args = parser.parse_args(argv)

    if args.full:
        n_sample, sample_seeds, n_medium, medium_seeds, per_config = 150, 5, 30, 30, 5
    else:
        n_sample, sample_seeds, n_medium, medium_seeds, per_config = 60, 5, 12, 30, 2

    start = time.perf_counter()
    sample = sample_instances(n_sample, args.seed)
    medium = medium_instances(n_medium, args.seed + 1)
    real = real_instances(n_medium, args.seed + 3)
    rows = (
        quality(sample, sample_seeds)
        + quality(medium, medium_seeds)
        + quality(medium, medium_seeds, ga_config=GA_SMALL, label="medium_small_ga")
        + quality(real, medium_seeds)
        + quality(real, medium_seeds, fitness=APP_FITNESS, label="real_app_fitness")
    )
    summary = summarize(rows)
    comparison = compare(rows)
    scale = scaling(per_config, args.seed + 2)
    ablation_rows = ablations(sample, medium, summary, real)

    write_csv(args.out / "benchmark_runs.csv", rows)
    write_csv(args.out / "benchmark_summary.csv", summary)
    write_csv(args.out / "comparisons.csv", comparison)
    write_csv(args.out / "scaling.csv", scale)
    write_csv(args.out / "ablations.csv", ablation_rows)
    sensitivity = summarize([r for name, cfg in SENSITIVITY.items() for r in quality(real, medium_seeds, fitness=cfg, label=name)])
    write_csv(args.out / "sensitivity.csv", sensitivity)

    _print_table(
        "QUALITY AND SUCCESS RATE (success = reached the brute-force optimum)",
        summary,
        ["class", "method", "runs", "found_rate", "mean_fitness", "mean_gap_pct", "success_rate", "mean_evaluations", "mean_ms", "violations"],
    )
    _print_table(
        "GA VS THE OTHERS (success-rate difference, paired bootstrap over instances; an interval containing 0 is no evidence of a difference)",
        comparison,
        ["class", "ga_minus", "success_rate_diff", "ci95_low", "ci95_high", "instances"],
    )
    _print_table("WEIGHT SENSITIVITY (real eateries, app spend_target)", sensitivity,
                 ["class", "method", "runs", "found_rate", "mean_fitness", "mean_gap_pct", "success_rate", "mean_evaluations", "mean_ms", "violations"])
    _print_table("ABLATIONS", ablation_rows, ["experiment", "variant", "metric", "value", "n"])
    by_size = []
    for eateries, dishes, members in SCALE_CONFIGS:
        for method in METHOD_ORDER:
            rs = [r for r in scale if (r["eateries"], r["dishes"], r["members"]) == (eateries, dishes, members) and r["method"] == method]
            if rs:
                by_size.append(
                    {
                        "size": f"{eateries}x{dishes}x{members}",
                        "combinations": int(statistics.mean(r["combinations"] for r in rs)),
                        "method": method,
                        "mean_gap_pct": round(statistics.mean(r["gap_pct"] for r in rs), 3),
                        "mean_ms": round(statistics.mean(r["seconds"] for r in rs) * 1000, 1),
                    }
                )
    _print_table("SCALING (size = eateries x dishes x members; gap is to the best known score)", by_size,
                 ["size", "combinations", "method", "mean_gap_pct", "mean_ms"])
    print(f"CSVs written to {args.out}  ({time.perf_counter() - start:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
