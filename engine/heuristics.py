"""Inexact baselines for the benchmark (plan.md step 7): random search and hill climbing.

Both reuse the GA's encoding, repair step and plan cache (ga.Run), so they score
exactly the same plans with exactly the same fitness and obey exactly the same hard
rules. Only the search strategy differs. Like the GA and brute force, they count
`evaluations` as distinct plans scored, and stop at `budget` of them, or earlier once a tiny search space is exhausted.

random_search  draw random plans, keep the best.
hill_climb     steepest ascent: from a random plan, move to the best plan that changes
               one gene (the eatery, or one member's choice) while that improves the
               score; at a local optimum, restart from a new random plan.
"""
from __future__ import annotations

from typing import Iterator

from .baselines import SearchResult
from .fitness import DEFAULT_CONFIG, FitnessConfig
from .ga import GAConfig, Run
from .hard_filter import hard_filter
from .models import Eatery, Group

_STALE_LIMIT = 300  # stop once this many draws (or restarts) in a row find no new plan: the space is exhausted


def _start(
    eateries: list[Eatery], group: Group, config: FitnessConfig, seed: int, allow_platters: bool
) -> tuple[Run | None, object]:
    filtered = hard_filter(eateries, group, allow_platters)
    if not filtered.valid_checks:
        return None, filtered
    return Run(filtered, group, config, GAConfig(seed=seed)), filtered


def _result(run: Run, filtered) -> SearchResult:
    if run.best is None:
        return SearchResult(None, None, run.evaluations, filtered)
    score, _, plan = run.best
    return SearchResult(plan, score, run.evaluations, filtered)


def random_search(
    eateries: list[Eatery],
    group: Group,
    config: FitnessConfig = DEFAULT_CONFIG,
    budget: int = 500,
    seed: int = 0,
    allow_platters: bool = False,
) -> SearchResult:
    run, filtered = _start(eateries, group, config, seed, allow_platters)
    if run is None:
        return SearchResult(None, None, 0, filtered)
    stale = 0
    while run.evaluations < budget and stale < _STALE_LIMIT:
        before = run.evaluations
        genes = run.repair(run.random_genes())
        if genes is not None:
            run.evaluate(genes)
        stale = stale + 1 if run.evaluations == before else 0
    return _result(run, filtered)


def _neighbors(run: Run, genes: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
    """Every plan one gene away: another eatery, or another choice for one member."""
    k = genes[0]
    for other in range(len(run.checks)):
        if other != k:
            neighbor = run.repair([other, *genes[1:]])
            if neighbor is not None:
                yield neighbor
    for i, options in enumerate(run.pools[k]):
        for choice in range(len(options)):
            if choice != genes[i + 1]:
                neighbor = run.repair([k, *genes[1 : i + 1], choice, *genes[i + 2 :]])
                if neighbor is not None and neighbor != genes:
                    yield neighbor


def hill_climb(
    eateries: list[Eatery],
    group: Group,
    config: FitnessConfig = DEFAULT_CONFIG,
    budget: int = 500,
    seed: int = 0,
    allow_platters: bool = False,
) -> SearchResult:
    run, filtered = _start(eateries, group, config, seed, allow_platters)
    if run is None:
        return SearchResult(None, None, 0, filtered)
    stale = 0
    while run.evaluations < budget and stale < _STALE_LIMIT // 5:
        before = run.evaluations
        current = run.repair(run.random_genes())
        if current is None:
            stale += 1
            continue
        run.evaluate(current)
        while run.evaluations < budget:
            best = None
            for candidate in _neighbors(run, current):
                if run.evaluations >= budget:
                    break
                run.evaluate(candidate)
                if best is None or run.key(candidate) > run.key(best):
                    best = candidate
            if best is not None and run.key(best) > run.key(current):
                current = best
            else:
                break  # local optimum: restart
        stale = stale + 1 if run.evaluations == before else 0
    return _result(run, filtered)
