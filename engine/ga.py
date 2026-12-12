"""Stage 2: the genetic algorithm (plan.md step 6).

Chromosome  [eatery, choice_1, ..., choice_N]. `eatery` indexes the valid eateries
            from the hard filter; `choice_i` indexes member i's options at that
            eatery (their allowed dishes first, then their allowed platters).
Repair      After crossover and mutation every chromosome is made valid again:
            indices are wrapped into the (possibly different) eatery's option
            lists, and every platter is brought within its sharing rule. A platter
            with too many sharers sends some back to a dish; one that is too small
            or too expensive recruits members who were eating alone; whoever still
            cannot afford it leaves. Chromosomes that cannot be repaired are
            dropped (the parent is kept instead). So the GA never scores, or
            returns, a plan that breaks a hard rule.
Operators   Tournament selection, uniform crossover (crossover_rate 0 gives a
            mutation-only GA), per-gene mutation, elitism, a seeded RNG.
Fitness     The real score_plan. Ties go to the cheaper plan, as in brute force.
Evaluations Plans are cached by chromosome; `evaluations` counts distinct plans
            scored, the same unit brute_force uses.

Known limit: repair is a heuristic. If several members can only afford platters
and the random start splits them across different platters, it may fail to
regroup them. The start tries many random draws, so this is rare; a run that
finds nothing although the filter says a plan exists reports `failed`.

Run a demo from the project root:
    python -m engine.ga
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass

from .baselines import SearchResult, beats, brute_force, plan_from_choices
from .fitness import DEFAULT_CONFIG, FitnessConfig, Score, score_plan
from .hard_filter import FilterResult, group_can_share, hard_filter
from .models import Eatery, Group, Plan, Platter


@dataclass(frozen=True)
class GAConfig:
    population: int = 50
    generations: int = 100
    tournament: int = 3
    crossover_rate: float = 0.8  # 0 gives a mutation-only GA
    mutation_rate: float = 0.1  # chance that each gene is replaced
    elitism: int = 2  # best individuals copied unchanged into the next generation
    patience: int | None = None  # stop after this many generations without improvement
    seed: int = 0

    def __post_init__(self):
        if self.population < 2:
            raise ValueError("population must be at least 2")
        if not 0 <= self.elitism < self.population:
            raise ValueError("elitism must be between 0 and population - 1")
        if self.tournament < 1:
            raise ValueError("tournament size must be at least 1")
        if self.generations < 1:
            raise ValueError("generations must be at least 1")
        if not (0 <= self.crossover_rate <= 1 and 0 <= self.mutation_rate <= 1):
            raise ValueError("rates must be between 0 and 1")
        if self.patience is not None and self.patience < 1:
            raise ValueError("patience must be at least 1 (or None)")


@dataclass(frozen=True)
class GAResult(SearchResult):
    history: tuple[float, ...] = ()  # best score after the start and after each generation
    seed: int = 0

    @property
    def failed(self) -> bool:
        """The filter says a plan exists but this run did not find one."""
        return not self.found and self.filter.has_plan


class _Run:
    def __init__(self, filtered: FilterResult, group: Group, fitness: FitnessConfig, cfg: GAConfig):
        self.checks = list(filtered.valid_checks)
        self.group, self.fitness, self.cfg = group, fitness, cfg
        self.names = [m.name for m in group.members]
        self.budgets = {m.name: m.budget for m in group.members}
        self.rng = random.Random(cfg.seed)
        # per eatery k and member i: the options, which of them are dishes, where each platter sits
        self.pools: list[list[tuple]] = []
        self.dish_idx: list[list[list[int]]] = []
        self.platter_pos: list[list[dict[str, int]]] = []
        for check in self.checks:
            pools, dishes, positions = [], [], []
            for name in self.names:
                d, p = check.options[name], check.platter_options.get(name, ())
                pools.append((*d, *p))
                dishes.append(list(range(len(d))))
                positions.append({pl.id: len(d) + j for j, pl in enumerate(p)})
            self.pools.append(pools)
            self.dish_idx.append(dishes)
            self.platter_pos.append(positions)
        self.cache: dict[tuple[int, ...], tuple[Score, int, Plan]] = {}
        self.evaluations = 0
        self.improvements = 0
        self.best: tuple[Score, int, Plan] | None = None

    # ----- scoring -----

    def evaluate(self, genes: tuple[int, ...]) -> tuple[Score, int, Plan]:
        hit = self.cache.get(genes)
        if hit is None:
            k = genes[0]
            combo = tuple(self.pools[k][i][c] for i, c in enumerate(genes[1:]))
            plan = plan_from_choices(self.checks[k].eatery.id, self.names, combo, self.budgets)
            if plan is None:
                raise RuntimeError("repair let an invalid plan through")
            score = score_plan(plan, self.checks[k].eatery, self.group, self.fitness)
            hit = (score, sum(p.paid for p in plan.picks), plan)
            self.cache[genes] = hit
            self.evaluations += 1
            if self.best is None or beats(score.total, hit[1], self.best[0].total, self.best[1]):
                self.best = hit
                self.improvements += 1
        return hit

    def key(self, genes: tuple[int, ...]) -> tuple[float, int]:
        score, cost, _ = self.evaluate(genes)
        return score.total, -cost

    # ----- repair -----

    def repair(self, genes) -> tuple[int, ...] | None:
        k = genes[0] % len(self.checks)
        pools = self.pools[k]
        choice = [g % len(pools[i]) for i, g in enumerate(genes[1:])]
        groups: dict[str, list[int]] = {}
        for i, c in enumerate(choice):
            if isinstance(pools[i][c], Platter):
                groups.setdefault(pools[i][c].id, []).append(i)
        for pid, who in groups.items():
            if not self._fix_group(k, choice, pid, who):
                return None
        return (k, *choice)

    def _fix_group(self, k: int, choice: list[int], pid: str, who: list[int]) -> bool:
        pools, rng, names = self.pools[k], self.rng, self.names
        platter = pools[who[0]][choice[who[0]]]

        def can_share() -> bool:
            return group_can_share(platter, [names[i] for i in who], self.budgets)

        def go_alone(i: int) -> bool:
            if not self.dish_idx[k][i]:
                return False  # this member can only order a platter
            choice[i] = rng.choice(self.dish_idx[k][i])
            return True

        # 1. too many sharers: send members who can order alone back to a dish
        while len(who) > platter.serves:
            flexible = [i for i in who if self.dish_idx[k][i]]
            if not flexible:
                return False
            i = rng.choice(flexible)
            go_alone(i)
            who.remove(i)
        # 2. too few, or the split is too dear: recruit members who are eating alone
        if not can_share():
            recruits = [
                i for i in range(len(names))
                if i not in who and pid in self.platter_pos[k][i] and not isinstance(pools[i][choice[i]], Platter)
            ]
            rng.shuffle(recruits)
            while recruits and len(who) < platter.serves and not can_share():
                i = recruits.pop()
                choice[i] = self.platter_pos[k][i][pid]
                who.append(i)
        # 3. still invalid: whoever cannot afford it (or a lone sharer) goes back to a dish
        while who and not can_share():
            if len(who) >= 2:
                price = platter.share_price(len(who))
                leaving = [i for i in who if self.budgets[names[i]] < price]
                if not leaving:
                    return False
            else:
                leaving = list(who)
            for i in leaving:
                if not go_alone(i):
                    return False
                who.remove(i)
        return True

    # ----- operators -----

    def random_genes(self) -> list[int]:
        k = self.rng.randrange(len(self.checks))
        return [k] + [self.rng.randrange(len(options)) for options in self.pools[k]]

    def select(self, pop: list[tuple[int, ...]]) -> tuple[int, ...]:
        return max((self.rng.choice(pop) for _ in range(self.cfg.tournament)), key=self.key)

    def crossover(self, a, b) -> tuple[list[int], list[int]]:
        c1, c2 = [], []
        for x, y in zip(a, b):
            if self.rng.random() < 0.5:
                c1.append(x)
                c2.append(y)
            else:
                c1.append(y)
                c2.append(x)
        return c1, c2

    def mutate(self, genes) -> list[int]:
        out = list(genes)
        for j in range(len(out)):
            if self.rng.random() < self.cfg.mutation_rate:
                if j == 0:
                    out[0] = self.rng.randrange(len(self.checks))
                else:
                    out[j] = self.rng.randrange(len(self.pools[out[0] % len(self.checks)][j - 1]))
        return out

    # ----- the loop -----

    def initial_population(self) -> list[tuple[int, ...]]:
        pop: list[tuple[int, ...]] = []
        for _ in range(self.cfg.population * 10):  # repair can fail; draw until the population is full
            if len(pop) == self.cfg.population:
                break
            genes = self.repair(self.random_genes())
            if genes is not None:
                pop.append(genes)
        while pop and len(pop) < self.cfg.population:
            pop.append(self.rng.choice(pop))
        return pop

    def run(self) -> list[float] | None:
        cfg, rng = self.cfg, self.rng
        pop = self.initial_population()
        if not pop:
            return None
        for genes in pop:
            self.evaluate(genes)
        history = [self.best[0].total]
        stale = 0
        for _ in range(cfg.generations):
            before = self.improvements
            pop.sort(key=self.key, reverse=True)
            nxt = pop[: cfg.elitism]
            while len(nxt) < cfg.population:
                a, b = self.select(pop), self.select(pop)
                kids = self.crossover(a, b) if rng.random() < cfg.crossover_rate else (list(a), list(b))
                for kid, parent in zip(kids, (a, b)):
                    child = self.repair(self.mutate(kid))
                    nxt.append(child if child is not None else parent)
                    self.evaluate(nxt[-1])
                    if len(nxt) == cfg.population:
                        break
            pop = nxt
            history.append(self.best[0].total)
            stale = 0 if self.improvements != before else stale + 1
            if cfg.patience is not None and stale >= cfg.patience:
                break
        return history


def run_ga(
    eateries: list[Eatery],
    group: Group,
    config: FitnessConfig = DEFAULT_CONFIG,
    ga_config: GAConfig = GAConfig(),
    allow_platters: bool = False,
) -> GAResult:
    filtered = hard_filter(eateries, group, allow_platters)
    if not filtered.valid_checks:
        return GAResult(None, None, 0, filtered, (), ga_config.seed)
    run = _Run(filtered, group, config, ga_config)
    history = run.run()
    if history is None:
        return GAResult(None, None, run.evaluations, filtered, (), ga_config.seed)
    score, _, plan = run.best
    return GAResult(plan, score, run.evaluations, filtered, tuple(history), ga_config.seed)


# ---------- terminal demo ----------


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
            False,
        ),
        (
            "GROUP H (budgets 150 / 100 / 100, outlets + table, ate at e1)",
            Group(
                members=(Member("Ejong", 150), Member("Peer 1", 100), Member("Peer 2", 100)),
                break_minutes=60,
                needs_outlets=True,
                needs_table=True,
                yesterday_eatery_id="e1",
            ),
            eateries,
            False,
        ),
        (
            "GROUP P (six people with P100 each, only Eatery E, platters on)",
            Group(members=tuple(Member(f"M{i}", 100) for i in range(1, 7)), break_minutes=60),
            [by_id["e5"]],
            True,
        ),
    ]
    for title, group, es, platters in cases:
        t0 = time.perf_counter()
        exact = brute_force(es, group, allow_platters=platters)
        t_exact = time.perf_counter() - t0
        t0 = time.perf_counter()
        ga = run_ga(es, group, allow_platters=platters)
        t_ga = time.perf_counter() - t0
        wins = sum(
            abs(run_ga(es, group, ga_config=GAConfig(seed=s), allow_platters=platters).score.total - exact.score.total) < 1e-9
            for s in range(30)
        )
        print(title)
        print(f"  brute_force  score {exact.score.total:.4f}  {exact.evaluations:>4} plans scored  {t_exact * 1000:6.1f} ms")
        print(f"  run_ga       score {ga.score.total:.4f}  {ga.evaluations:>4} plans scored  {t_ga * 1000:6.1f} ms")
        print(f"  reached the brute-force score in {wins}/30 seeded runs\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
