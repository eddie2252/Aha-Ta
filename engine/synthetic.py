"""Fake eateries and groups of any size, for the scale benchmark (benchmark.py).

Everything is random but seeded: the same rng seed gives the same data.

The distributions below are ASSUMPTIONS, not measurements of any real eatery.
Results on this data show how the algorithms behave on data shaped like this, and
nothing more. In particular, how often a platter helps depends directly on
`platter_per_head`, which is a free parameter here.
"""
from __future__ import annotations

import random
from datetime import date

from .models import ALLERGENS, Dish, Eatery, Group, Member, Platter

_PRICE_RANGE = {"rice": (45, 150), "noodles": (40, 130), "snack": (20, 70), "dessert": (30, 90), "drink": (15, 40)}
_CATEGORY_WEIGHTS = {"rice": 4, "noodles": 3, "snack": 2, "dessert": 1, "drink": 1}
_PLATTER_CATEGORIES = ("rice", "noodles", "snack")


def _allergen_tags(rng: random.Random) -> dict[str, str]:
    # per allergen: 76% none, 12% contains, 12% unknown
    return {a: rng.choices(("none", "contains", "unknown"), weights=(76, 12, 12))[0] for a in ALLERGENS}


def random_eateries(
    rng: random.Random,
    count: int,
    dishes: int = 6,
    platters: int = 1,
    platter_per_head: tuple[int, int] = (45, 90),
) -> list[Eatery]:
    """`platter_per_head` is the price per person when a platter is full (price / serves)."""
    categories, weights = zip(*_CATEGORY_WEIGHTS.items())
    eateries = []
    for n in range(1, count + 1):
        menu = []
        for d in range(1, dishes + 1):
            category = rng.choices(categories, weights=weights)[0]
            low, high = _PRICE_RANGE[category]
            menu.append(Dish(f"d{d}", f"SYNTH dish {d}", rng.randint(low, high), category, _allergen_tags(rng)))
        shared = []
        for p in range(1, platters + 1):
            serves = rng.randint(3, 5)
            shared.append(
                Platter(
                    f"p{p}",
                    f"SYNTH platter {p}",
                    rng.randint(*platter_per_head) * serves,
                    serves,
                    rng.choice(_PLATTER_CATEGORIES),
                    _allergen_tags(rng),
                )
            )
        eateries.append(
            Eatery(
                id=f"s{n}",
                name=f"SYNTH-{n}",
                walk_minutes=rng.randint(2, 14),
                halal_signage_observed=rng.random() < 0.6,
                has_tables=rng.random() < 0.7,
                has_outlets=rng.random() < 0.4,
                wait_minutes=rng.randint(3, 15),
                eat_minutes=rng.randint(10, 25),
                last_verified=date(2026, 12, 1),
                dishes=tuple(menu),
                platters=tuple(shared),
            )
        )
    return eateries


def scale_group(rng: random.Random, members: int, eatery_ids: list[str]) -> Group:
    """A group with fairly generous budgets, so that large groups still have valid plans."""
    people = tuple(
        Member(
            name=f"M{i}",
            budget=rng.randrange(60, 201, 5),
            halal_required=rng.random() < 0.15,
            allergies=frozenset(rng.sample(ALLERGENS, 1)) if rng.random() < 0.15 else frozenset(),
        )
        for i in range(1, members + 1)
    )
    return Group(
        members=people,
        break_minutes=rng.choice((45, 60, 90)),
        needs_outlets=rng.random() < 0.3,
        needs_table=rng.random() < 0.3,
        yesterday_eatery_id=rng.choice(eatery_ids) if rng.random() < 0.5 else None,
    )
