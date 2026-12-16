"""Seeded random groups for tests and the benchmark (plan.md sections 1 and 13).

The same seed always gives the same group. The mix is deliberately harsh: a
fair share of groups come out with no valid plan, because the filter's
"no valid plan" path needs testing as much as the happy path.
"""
from __future__ import annotations

import random

from .models import ALLERGENS, WANT_TYPES, Group, Member

BREAK_PRESETS = (30, 45, 60, 90)  # the presets on the setup screen


def random_group(
    rng: random.Random,
    eatery_ids: list[str] | None = None,
    min_members: int = 2,
    max_members: int = 4,
    budgets: list[int] | None = None,  # measured budgets to draw from; None keeps the 50-200 range
    min_budget: int = 50,
    strict_unknown: bool = True,
) -> Group:
    size = rng.randint(min_members, max_members)
    members = []
    for i in range(1, size + 1):
        members.append(
            Member(
                name=f"M{i}",
                budget=rng.choice(budgets) if budgets else rng.randrange(min_budget, 201, 5),
                halal_required=rng.random() < 0.25,
                allergies=frozenset(),
                wants=frozenset(rng.sample(WANT_TYPES, rng.randint(1, 2))) if rng.random() < 0.3 else frozenset(),
            )
        )
    return Group(
        members=tuple(members),
        break_minutes=rng.choice(BREAK_PRESETS),
        needs_outlets=rng.random() < 0.3,
        unknown_is_unsafe=strict_unknown or rng.random() < 0.8,
        yesterday_eatery_id=rng.choice(eatery_ids) if eatery_ids and rng.random() < 0.5 else None,
    )
