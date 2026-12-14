"""Soft scoring of a plan. Higher is better. Hard rules live in hard_filter.py;
this module assumes the plan already obeys them.

Four terms, each 0..1, combined with weights that add up to 1:

  walking        1 - walk_minutes / walk_cap_minutes (never below 0)
  amenities      0 if the group needs outlets and the eatery has none, else 1
  affordability  money left as a share of each member's budget, 1 - paid/budget,
                 combined as the average or the worst-off member (config.fairness)
  variety        0 if it is yesterday's eatery, else 1

Every normalizer is a fixed constant (not "relative to the other candidates"),
so a plan's score does not change when other eateries are excluded by
"try another place", and scores are comparable across methods in the benchmark.

Weights, in "minutes of walking" (1 minute costs 0.35 / 15 = 0.0233):
  walking 0.35        the main everyday cost of choosing a place on a short break
  amenities 0.25      no outlets when outlets were asked for costs 0.25, about 11 min
                      of walking
  variety 0.30        repeating yesterday's eatery costs 0.30, about 13 min of walking:
                      the group would rather walk a lot than eat there again
  affordability 0.10  a tie-breaker on purpose: spending 10% more of everyone's
                      budget costs 0.01, about 0.4 min. Without a quality signal for
                      dishes, a big weight here would just pick the cheapest item.
These numbers are starting guesses; the benchmark should test how sensitive the
chosen plans are to them.

Run a demo from the project root:
    python -m engine.fitness
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .models import Eatery, Group, Plan

FAIRNESS_MODES = ("average", "worst_off")
TERMS = ("walking", "amenities", "affordability", "variety")


@dataclass(frozen=True)
class FitnessConfig:
    walking: float = 0.35
    amenities: float = 0.25
    affordability: float = 0.10
    variety: float = 0.30
    walk_cap_minutes: int = 15  # a walk this long or longer scores 0
    fairness: str = "average"  # "average" or "worst_off"
    spend_target: float | None = None  # None: cheaper is better. 0.85: best when each person spends 85% of budget

    def __post_init__(self):
        weights = self.weights
        if any(w < 0 for w in weights.values()):
            raise ValueError("weights must not be negative")
        if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-9):
            raise ValueError(f"weights must add up to 1, got {sum(weights.values())}")
        if self.walk_cap_minutes <= 0:
            raise ValueError("walk_cap_minutes must be positive")
        if self.fairness not in FAIRNESS_MODES:
            raise ValueError(f"fairness must be one of {FAIRNESS_MODES}, got {self.fairness!r}")

    @property
    def weights(self) -> dict[str, float]:
        return {t: getattr(self, t) for t in TERMS}


DEFAULT_CONFIG = FitnessConfig()
# What the web app actually runs (app/routes.py); the benchmark tests it as real_app_fitness.
APP_FITNESS = FitnessConfig(walking=0.30, amenities=0.20, affordability=0.30, variety=0.20, spend_target=0.85)


@dataclass(frozen=True)
class Score:
    total: float
    terms: dict[str, float]  # each 0..1, higher is better (the result-screen bars)
    contributions: dict[str, float]  # term * weight; these add up to total


def walking_score(eatery: Eatery, config: FitnessConfig = DEFAULT_CONFIG) -> float:
    return max(0.0, 1.0 - eatery.walk_minutes / config.walk_cap_minutes)


def amenities_score(eatery: Eatery, group: Group) -> float:
    return 1.0 if eatery.has_outlets or not group.needs_outlets else 0.0


def variety_score(eatery: Eatery, group: Group) -> float:
    return 0.0 if group.yesterday_eatery_id == eatery.id else 1.0


def affordability_score(plan: Plan, group: Group, config: FitnessConfig = DEFAULT_CONFIG) -> float:
    budgets = {m.name: m.budget for m in group.members}
    left = []
    for pick in plan.picks:
        budget = budgets[pick.member]
        if budget <= 0 or pick.paid > budget:
            raise ValueError(f"{pick.member} pays P{pick.paid} with a budget of P{budget}: not a valid plan")
        share = pick.paid / budget
        t = config.spend_target
        left.append(1.0 - share if t is None else 1.0 - abs(share - t) / max(t, 1 - t))
    return min(left) if config.fairness == "worst_off" else math.fsum(left) / len(left)


def score_plan(
    plan: Plan, eatery: Eatery, group: Group, config: FitnessConfig = DEFAULT_CONFIG
) -> Score:
    if plan.eatery_id != eatery.id:
        raise ValueError(f"plan is for {plan.eatery_id!r} but eatery is {eatery.id!r}")
    if sorted(p.member for p in plan.picks) != sorted(m.name for m in group.members):
        raise ValueError("a plan needs exactly one pick per group member")

    terms = {
        "walking": walking_score(eatery, config),
        "amenities": amenities_score(eatery, group),
        "affordability": affordability_score(plan, group, config),
        "variety": variety_score(eatery, group),
    }
    contributions = {t: terms[t] * w for t, w in config.weights.items()}
    return Score(math.fsum(contributions.values()), terms, contributions)


# ---------- terminal demo ----------


def main() -> int:
    # Local imports: the scoring code above has no dependency on the filter or loader.
    from .data_loader import SAMPLE_PATH, load_eateries
    from .hard_filter import hard_filter
    from .models import Member, Pick

    group = Group(
        members=(Member("Ejong", 150), Member("Peer 1", 100), Member("Peer 2", 100)),
        break_minutes=60,
        needs_outlets=True,
        yesterday_eatery_id="e1",
    )
    print("Group: break 60 min, P150 / P100 / P100, needs outlets, ate at e1 yesterday")
    print("Each member takes their cheapest allowed dish (no coupling yet, so that is optimal).\n")
    scored = []
    for check in hard_filter(load_eateries(SAMPLE_PATH), group).valid_checks:
        picks = tuple(
            Pick.for_dish(name, min(dishes, key=lambda d: d.price)) for name, dishes in check.options.items()
        )
        scored.append((score_plan(Plan(check.eatery.id, picks), check.eatery, group), check.eatery))

    print(f"{'eatery':<18} {'total':>6}   " + "  ".join(f"{t:>13}" for t in TERMS))
    for score, eatery in sorted(scored, key=lambda x: -x[0].total):
        print(
            f"{eatery.id} {eatery.name:<15} {score.total:>6.3f}   "
            + "  ".join(f"{score.terms[t]:>13.3f}" for t in TERMS)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
