"""Exact search (plan.md step 5). random_search and hill_climb join this file in step 7.

brute_force       scores every combination of allowed dishes. The reference answer,
                  and the slow one: combinations multiply with every member.
independent_best  gives every member their cheapest allowed dish. A baseline, not
                  exact. It is optimal only when a cheaper dish is always better
                  (spend_target=None, platters off): then a member's score only falls
                  as their own price rises. With spend_target set (the app's 0.85) the
                  best spend is not the lowest, so it can miss the optimum even with
                  platters off. It shows what ignoring sharing and spend costs.

Both run the real hard filter and the real fitness, and return the same SearchResult.

Ties: the higher score wins. Equal scores go to the plan with the smaller total paid
(this matters in worst_off mode, where members who are not the poorest could
otherwise get an arbitrary pricier dish), then to whichever comes first (eatery
order, then menu order).

Platters: brute_force(allow_platters=True) also lets members join shared platters,
which couples their choices. independent_best ignores platters by design, so with
platters on it can miss the optimum too; the gap between the two is what the GA is for.

Run a demo from the project root:
    python -m engine.baselines
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from typing import Callable, Iterator

from .fitness import DEFAULT_CONFIG, FitnessConfig, Score, score_plan
from .hard_filter import EateryCheck, FilterResult, group_can_share, hard_filter
from .models import Eatery, Group, Pick, Plan, Platter

# About 1.5 seconds of scoring (roughly 7 microseconds per plan). The scaling test raises it on purpose.
DEFAULT_MAX_COMBINATIONS = 200_000
_TIE = 1e-12  # scores closer than this count as equal


class TooManyCombinations(ValueError):
    """brute_force refused to run because it would take too long."""


@dataclass(frozen=True)
class SearchResult:
    plan: Plan | None  # None means no valid plan
    score: Score | None
    evaluations: int  # how many complete plans were scored
    filter: FilterResult  # holds the reasons when there is no plan

    @property
    def found(self) -> bool:
        return self.plan is not None


def count_combinations(filtered: FilterResult) -> int:
    """How many plans brute force would score: the product of each member's
    options, summed over the valid eateries."""
    return sum(
        math.prod(len(c.options[n]) + len(c.platter_options.get(n, ())) for n in c.options)
        for c in filtered.valid_checks
    )


Candidates = Callable[[EateryCheck, Group], Iterator[Plan]]


def plan_from_choices(eatery_id: str, names: list[str], combo: tuple, budgets: dict[str, int]) -> Plan | None:
    """One choice per member -> a Plan, or None if some platter has an invalid sharing group."""
    sharers: dict[str, list[str]] = {}
    for name, item in zip(names, combo):
        if isinstance(item, Platter):
            sharers.setdefault(item.id, []).append(name)
    picks = []
    for name, item in zip(names, combo):
        if isinstance(item, Platter):
            who = sharers[item.id]
            if not group_can_share(item, who, budgets):
                return None
            picks.append(Pick(name, item.id, "platter", item.share_price(len(who))))
        else:
            picks.append(Pick.for_dish(name, item))
    return Plan(eatery_id, tuple(picks))


def _all_combinations(check: EateryCheck, group: Group) -> Iterator[Plan]:
    names = [m.name for m in group.members]
    budgets = {m.name: m.budget for m in group.members}
    pools = [(*check.options[n], *check.platter_options.get(n, ())) for n in names]
    for combo in itertools.product(*pools):
        plan = plan_from_choices(check.eatery.id, names, combo, budgets)
        if plan is not None:  # combinations with a bad sharing group are skipped, not scored
            yield plan


def _cheapest_each(check: EateryCheck, group: Group) -> Iterator[Plan]:
    picks = tuple(
        Pick.for_dish(m.name, min(check.options[m.name], key=lambda d: d.price)) for m in group.members
    )
    yield Plan(check.eatery.id, picks)


def beats(total: float, cost: int, best_total: float, best_cost: int) -> bool:
    if total > best_total + _TIE:
        return True
    return abs(total - best_total) <= _TIE and cost < best_cost


def _search(filtered: FilterResult, group: Group, config: FitnessConfig, candidates: Candidates) -> SearchResult:
    best_plan: Plan | None = None
    best_score: Score | None = None
    best_cost = 0
    evaluations = 0
    for check in filtered.valid_checks:
        for plan in candidates(check, group):
            score = score_plan(plan, check.eatery, group, config)
            evaluations += 1
            cost = sum(p.paid for p in plan.picks)
            if best_score is None or beats(score.total, cost, best_score.total, best_cost):
                best_plan, best_score, best_cost = plan, score, cost
    return SearchResult(best_plan, best_score, evaluations, filtered)


def brute_force(
    eateries: list[Eatery],
    group: Group,
    config: FitnessConfig = DEFAULT_CONFIG,
    max_combinations: int = DEFAULT_MAX_COMBINATIONS,
    allow_platters: bool = False,
) -> SearchResult:
    filtered = hard_filter(eateries, group, allow_platters)
    needed = count_combinations(filtered)
    if needed > max_combinations:
        raise TooManyCombinations(
            f"{needed:,} combinations is more than the cap of {max_combinations:,}; "
            "raise max_combinations on purpose if you really want to wait"
        )
    return _search(filtered, group, config, _all_combinations)


def independent_best(
    eateries: list[Eatery], group: Group, config: FitnessConfig = DEFAULT_CONFIG
) -> SearchResult:
    """Cheapest allowed dish for everyone. A baseline, not exact; never uses platters (see the module docstring)."""
    return _search(hard_filter(eateries, group), group, config, _cheapest_each)


# ---------- terminal demo ----------


def _show(label: str, result: SearchResult, eatery_by_id: dict[str, Eatery], seconds: float) -> None:
    if not result.found:
        cause, count = result.filter.most_limiting
        print(f"  {label:<21} no valid plan (most limiting: {cause}, {count} eateries)")
        return
    eatery = eatery_by_id[result.plan.eatery_id]
    items = {i.id: i for i in (*eatery.dishes, *eatery.platters)}
    orders = ", ".join(f"{p.member}: {items[p.item_id].name} P{p.paid}" for p in result.plan.picks)
    print(
        f"  {label:<21} {eatery.name} score {result.score.total:.4f} | {orders}\n"
        f"  {'':<21} {result.evaluations} plans scored in {seconds * 1000:.2f} ms"
    )


def main() -> int:
    from .data_loader import SAMPLE_PATH, load_eateries
    from .models import Member

    eateries = load_eateries(SAMPLE_PATH)
    by_id = {e.id: e for e in eateries}
    cases = [
        (
            "GROUP 1 (budgets 75 / 60 halal / 55 no shellfish, 50 min)",
            Group(
                members=(
                    Member("Ejong", 75),
                    Member("Peer 1", 60, halal_required=True),
                    Member("Peer 2", 55, allergies=frozenset({"shellfish"})),
                ),
                break_minutes=50,
            ),
            eateries,
        ),
        (
            "GROUP H (budgets 150 / 100 / 100, outlets + table, ate at e1)",
            Group(
                members=(Member("Ejong", 150), Member("Peer 1", 100), Member("Peer 2", 100)),
                break_minutes=60,
                needs_outlets=True,
                yesterday_eatery_id="e1",
            ),
            eateries,
        ),
        (
            "GROUP 2 (Peer 2 has P25, no valid plan)",
            Group(
                members=(
                    Member("Ejong", 75),
                    Member("Peer 1", 60, halal_required=True),
                    Member("Peer 2", 25, allergies=frozenset({"shellfish"})),
                ),
                break_minutes=50,
            ),
            eateries,
        ),
        (
            "GROUP P (six people with P100 each, only Eatery E)",
            Group(members=tuple(Member(f"M{i}", 100) for i in range(1, 7)), break_minutes=60),
            [by_id["e5"]],
        ),
    ]
    runs = (
        ("brute_force", lambda es, g: brute_force(es, g)),
        ("independent_best", lambda es, g: independent_best(es, g)),
        ("brute_force+platters", lambda es, g: brute_force(es, g, allow_platters=True)),
    )
    for title, group, es in cases:
        print(title)
        for label, fn in runs:
            start = time.perf_counter()
            result = fn(es, group)
            _show(label, result, by_id, time.perf_counter() - start)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
