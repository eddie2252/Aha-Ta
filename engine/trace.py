"""A worked example: one group followed through every stage of the engine.

    python -m engine.trace                        # four people, the 5 sample eateries
    python -m engine.trace --scenario sharing     # six people, only Eatery E: repair at work
    python -m engine.trace --scenario real        # the 13 Foodpanda eateries, the app's fitness
    python -m engine.trace --seed 3

Everything printed comes from the real engine code, not from a re-implementation,
and nothing time-dependent is printed, so the same seed gives the same text.
"""
from __future__ import annotations

import argparse
from collections import Counter

from .baselines import TooManyCombinations, brute_force, count_combinations, independent_best
from .benchmark import real_instances
from .data_loader import REAL_PATH, SAMPLE_PATH, load_eateries
from .fitness import APP_FITNESS, DEFAULT_CONFIG, TERMS
from .ga import GAConfig, GAResult, Run, run_ga
from .hard_filter import group_can_share, hard_filter
from .models import Eatery, Group, Member, Platter
from .validate import plan_violations

_LABELS = {
    "walking": "walking",
    "amenities": "outlets",
    "affordability": "affordability",
    "variety": "not yesterday's place",
}


def _describe_group(group: Group) -> list[str]:
    lines = []
    for m in group.members:
        extras = []
        if m.halal_required:
            extras.append("halal")
        if m.allergies:
            extras.append("allergic to " + ", ".join(sorted(m.allergies)))
        extras.append("wants " + "/".join(sorted(m.effective_wants)) + ("" if m.wants else " (default)"))
        lines.append(f"    {m.name}: P{m.budget}, " + ", ".join(extras))
    needs = ["outlets"] if group.needs_outlets else []
    lines.append(f"    break {group.break_minutes} min; needs {', '.join(needs) or 'nothing special'}; "
                 f"ate at {group.yesterday_eatery_id or 'no listed place'} yesterday; "
                 f"unknown allergen info counts as {'unsafe' if group.unknown_is_unsafe else 'safe'}")
    return lines


def _decode(run: Run, genes) -> tuple[str, list[str]]:
    """A chromosome as words, plus any platter problems it has."""
    k = genes[0] % len(run.checks)
    items = [run.pools[k][i][g % len(run.pools[k][i])] for i, g in enumerate(genes[1:])]
    counts = Counter(it.id for it in items if isinstance(it, Platter))
    parts, problems = [], []
    for name, item in zip(run.names, items):
        if isinstance(item, Platter):
            parts.append(f"{name}: {item.name} (shared by {counts[item.id]})")
        else:
            parts.append(f"{name}: {item.name} P{item.price}")
    for pid, n in counts.items():
        platter = next(it for it in items if isinstance(it, Platter) and it.id == pid)
        who = [nm for nm, it in zip(run.names, items) if isinstance(it, Platter) and it.id == pid]
        if not group_can_share(platter, who, run.budgets):
            problems.append(f"{platter.name} has {n} sharer(s) but needs 2 to {platter.serves}, each able to pay the split")
    return f"{run.checks[k].eatery.name} | " + " | ".join(parts), problems


def trace(group: Group, eateries: list[Eatery], allow_platters: bool = True, seed: int = 0, out=print, fitness=DEFAULT_CONFIG) -> GAResult:
    out("STAGE 0  INPUT")
    for line in _describe_group(group):
        out(line)
    out(f"    shared platters: {'allowed' if allow_platters else 'off'}\n")

    # ---- stage 1 ----
    filtered = hard_filter(eateries, group, allow_platters)
    out("STAGE 1  HARD FILTER (rules that can never be broken; what survives is the search space)")
    for check in filtered.checks:
        e = check.eatery
        if not check.valid:
            out(f"    [out] {e.name} ({e.total_minutes} of {group.break_minutes} min)")
            for reason in check.reasons:
                out(f"            - {reason.text}")
            continue
        out(f"    [ok]  {e.name} ({e.total_minutes} of {group.break_minutes} min)")
        for name in check.options:
            dishes = ", ".join(f"{d.name} P{d.price}" for d in check.options[name]) or "(none alone)"
            shared = "; ".join(f"{p.name} P{p.price}/{p.serves} max" for p in check.platter_options.get(name, ()))
            out(f"            {name}: {dishes}" + (f"  | can share: {shared}" if shared else ""))
    combos = count_combinations(filtered)
    out(f"    -> {len(filtered.valid_checks)} valid eatery(ies), {combos:,} dish/platter combinations to choose from\n")
    if not filtered.valid_checks:
        cause, count = filtered.most_limiting
        out(f"    No valid plan. Most limiting: {cause} (ruled out {count} eateries).")
        return GAResult(None, None, 0, filtered)

    # ---- stage 2 ----
    run = Run(filtered, group, fitness, GAConfig(seed=seed))
    out("STAGE 2  ENCODING (a plan becomes a list of whole numbers)")
    out("    chromosome = [eatery, choice for " + ", ".join(run.names) + "]")
    out("    eatery numbers: " + ", ".join(f"{k} = {c.eatery.name}" for k, c in enumerate(run.checks)))
    out("    a choice number indexes that member's options at the chosen eatery (dishes first, then platters)")
    k = 0
    out(f"    e.g. at {run.checks[0].eatery.name}: " + "; ".join(
        f"{n}: " + ", ".join(f"{i}={o.name}" for i, o in enumerate(run.pools[0][j])) for j, n in enumerate(run.names)))
    out("")

    # ---- stage 3 ----
    out("STAGE 3  OPERATORS (how new plans are made, and how broken ones are repaired)")
    bad = None
    for _ in range(3000):
        genes = run.random_genes()
        text, problems = _decode(run, genes)
        if problems:
            bad = (genes, text, problems)
            break
    if bad:
        genes, text, problems = bad
        fixed = run.repair(genes)
        out(f"    a random plan {genes}")
        out(f"        {text}")
        for p in problems:
            out(f"        problem: {p}")
        if fixed is None:
            out("        repair could not fix it, so this plan is dropped and its parent is kept")
        else:
            out(f"    after repair {list(fixed)}")
            out(f"        {_decode(run, fixed)[0]}")
    else:
        out("    3000 random plans were all valid already (nothing here can break the sharing rule)")
    parents = []
    while len(parents) < 2:
        repaired = run.repair(run.random_genes())
        if repaired is not None:
            parents.append(repaired)
    a, b = parents
    child = run.crossover(a, b)[0]
    out(f"    crossover of {list(a)} and {list(b)} -> {child} (each gene taken from either parent)")
    mutated = run.mutate(child)
    out(f"    mutation (each gene replaced with probability {run.cfg.mutation_rate}) -> {mutated}")
    repaired = run.repair(mutated)
    out(f"    repair -> {list(repaired) if repaired else 'dropped'}\n")

    # ---- stage 4 ----
    result = run_ga(eateries, group, fitness, GAConfig(seed=seed), allow_platters)
    out(f"STAGE 4  GENETIC ALGORITHM (population {GAConfig().population}, {GAConfig().generations} generations, "
        f"tournament {GAConfig().tournament}, crossover {GAConfig().crossover_rate}, mutation {GAConfig().mutation_rate}, "
        f"elitism {GAConfig().elitism}, seed {seed})")
    if not result.found:
        out("    the GA found no plan" + (" although the filter says one exists" if result.failed else ""))
        return result
    gains = [(g, v) for g, (prev, v) in enumerate(zip(result.history, result.history[1:]), 1) if v > prev]
    out(f"    best score at the start: {result.history[0]:.4f}")
    for gen, value in gains:
        out(f"    generation {gen:>3}: improved to {value:.4f}")
    out(f"    {result.evaluations} distinct plans scored\n")

    # ---- stage 5 ----
    eatery = next(e for e in eateries if e.id == result.plan.eatery_id)
    score = result.score
    out(f"STAGE 5  THE RECOMMENDATION AND ITS SCORE: {eatery.name}")
    items = {i.id: i for i in (*eatery.dishes, *eatery.platters)}
    budgets = {m.name: m.budget for m in group.members}
    for pick in result.plan.picks:
        budget = budgets[pick.member]
        share = pick.paid / budget
        target = fitness.spend_target

        if target is None:
            value = 1.0 - share
            detail = f"{value:.3f} of budget left"
        else:
            value = 1.0 - abs(share - target) / max(target, 1 - target)
            detail = (
                f"{share:.1%} spent, target {target:.1%}, "
                f"affordability {value:.3f}"
            )

        out(
            f"    {pick.member} orders {items[pick.item_id].name}, "
            f"pays P{pick.paid} of P{budget} -> {detail}"
        )

    mode = fitness.fairness
    out(
        f"    affordability = "
        f"{'average' if mode == 'average' else 'lowest'} "
        f"of individual scores = {score.terms['affordability']:.4f}"
    )
    out(f"    {'term':<22}{'value':>7}{'weight':>8}{'adds':>8}")
    for term in TERMS:
        out(f"    {_LABELS[term]:<22}{score.terms[term]:>7.3f}{fitness.weights[term]:>8.2f}{score.contributions[term]:>8.4f}")
    out(f"    {'TOTAL':<22}{'':>7}{'':>8}{score.total:>8.4f}\n")

    # ---- stage 6 ----
    out("STAGE 6  CROSS-CHECKS")
    try:
        exact = brute_force(eateries, group, fitness, allow_platters=allow_platters)
        verdict = "same score" if abs(exact.score.total - score.total) < 1e-9 else f"the GA is {exact.score.total - score.total:.4f} short"
        out(f"    brute force (tries all {exact.evaluations} valid plans): best {exact.score.total:.4f} -> {verdict}")
    except TooManyCombinations:
        out("    brute force: skipped, too many combinations")
    shortcut = independent_best(eateries, group, fitness)
    out("    best individual affordability, platters ignored: "
        + (f"{shortcut.score.total:.4f}" if shortcut.found else "no plan"))
    problems = plan_violations(result.plan, eateries, group)
    out("    independent rule check of the recommendation: "
        + ("0 violations" if not problems else "; ".join(problems)))
    return result


def scenarios() -> dict[str, tuple[Group, bool, bool]]:
    """name -> (group, allow_platters, use only Eatery E)"""
    return {
        "default": (
            Group(
                members=(
                    Member("Ejong", 150),
                    Member("Peer 1", 100, halal_required=True),
                    Member("Peer 2", 100, allergies=frozenset({"shellfish"})),
                    Member("Peer 3", 90),
                ),
                break_minutes=60,
                yesterday_eatery_id="e1",
            ),
            True,
            False,
        ),
        "sharing": (
            Group(members=tuple(Member(f"M{i}", 100) for i in range(1, 7)), break_minutes=60),
            True,
            True,
        ),
    }


def real_scenario() -> tuple[Group, list[Eatery]]:
    """First real benchmark group where platters help; else a fixed group of four."""
    eateries = load_eateries(REAL_PATH)
    for inst in real_instances(100, 174):  # 174 = the benchmark's seed 171 + 3
        on = brute_force(
    eateries,
    inst.group,
    APP_FITNESS,
    allow_platters=True
)
        off = brute_force(eateries, inst.group, APP_FITNESS, allow_platters=False)
        if not off.found or on.score.total > off.score.total + 1e-9:
            return inst.group, eateries
    return Group(members=tuple(Member(f"M{i}", b) for i, b in enumerate((250, 200, 150, 100), 1)), break_minutes=90), eateries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Follow one group through the whole engine.")
    parser.add_argument("--scenario", choices=[*scenarios(), "real"], default="default")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.scenario == "real":
        group, eateries = real_scenario()
        trace(group, eateries, True, args.seed, fitness=APP_FITNESS)
        return 0
    group, platters, only_e5 = scenarios()[args.scenario]
    eateries = load_eateries(SAMPLE_PATH)
    if only_e5:
        eateries = [e for e in eateries if e.id == "e5"]
    trace(group, eateries, platters, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
