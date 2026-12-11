"""Plain data classes for the Ahata engine. No Flask imports, no file I/O.

Limits below come from contract.md (section 1).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

ALLERGENS = ("peanuts", "shellfish", "egg", "fish", "milk", "gluten")
ALLERGEN_STATES = ("contains", "none", "unknown")
CATEGORIES = ("rice", "noodles", "snack", "dessert", "drink")

# What a member can say they want. Drinks are deliberately not an option.
WANT_TYPES = ("meal", "snack", "dessert")
WANT_CATEGORIES = {
    "meal": frozenset({"rice", "noodles"}),
    "snack": frozenset({"snack"}),
    "dessert": frozenset({"dessert"}),
}
DEFAULT_WANTS = frozenset({"meal"})  # what a member who ticked nothing gets; tick all three for anything

MIN_MEMBERS, MAX_MEMBERS = 2, 10
MAX_NAME_LEN = 30
MIN_BUDGET, MAX_BUDGET = 0, 500
MIN_BREAK, MAX_BREAK = 10, 180
MIN_SHARERS = 2  # a platter needs at least this many people


def _is_int(value) -> bool:
    # bool is a subclass of int in Python; True must not pass as a number.
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Dish:
    id: str
    name: str
    price: int  # whole pesos, one person
    category: str  # one of CATEGORIES
    allergens: dict[str, str]  # all six ALLERGENS present, each one of ALLERGEN_STATES


@dataclass(frozen=True)
class Platter:
    """A dish that 2..serves people split. Separate from Dish on purpose:
    a Dish has one price and one eater, a Platter has a total price and
    several eaters, so mixing them in one type invites bugs."""

    id: str
    name: str
    price: int  # total price of the whole platter
    serves: int  # most people who can share it
    category: str  # one of CATEGORIES, like a dish (a drink platter is never valid)
    allergens: dict[str, str]

    def share_price(self, sharers: int) -> int:
        """What each sharer pays. Rounded UP to a whole peso so a budget
        check never undercounts. This is the single place that rule lives:
        hard filter, fitness, brute force and GA must all call it."""
        if not MIN_SHARERS <= sharers <= self.serves:
            raise ValueError(
                f"{self.id}: {sharers} sharers is outside {MIN_SHARERS}..{self.serves}"
            )
        return -(-self.price // sharers)  # integer ceiling division


@dataclass(frozen=True)
class Eatery:
    id: str
    name: str
    walk_minutes: int  # one way, from the main gate
    halal_signage_observed: bool
    has_tables: bool
    has_outlets: bool
    wait_minutes: int
    eat_minutes: int
    last_verified: date
    dishes: tuple[Dish, ...]
    platters: tuple[Platter, ...] = ()

    @property
    def total_minutes(self) -> int:
        """walk_there + wait + eat + walk_back (the plan's time check)."""
        return 2 * self.walk_minutes + self.wait_minutes + self.eat_minutes


@dataclass(frozen=True)
class Member:
    name: str
    budget: int  # whole pesos, this one meal
    halal_required: bool = False
    allergies: frozenset[str] = frozenset()
    wants: frozenset[str] = frozenset()  # any of WANT_TYPES; nothing ticked means DEFAULT_WANTS

    @property
    def effective_wants(self) -> frozenset[str]:
        return self.wants or DEFAULT_WANTS

    def __post_init__(self):
        if not isinstance(self.name, str) or not 1 <= len(self.name.strip()) <= MAX_NAME_LEN:
            raise ValueError(f"name must be 1 to {MAX_NAME_LEN} characters")
        if not _is_int(self.budget) or not MIN_BUDGET <= self.budget <= MAX_BUDGET:
            raise ValueError(f"budget must be a whole number from {MIN_BUDGET} to {MAX_BUDGET}")
        unknown = set(self.allergies) - set(ALLERGENS)
        if unknown:
            raise ValueError(f"unknown allergies: {sorted(unknown)}")
        bad_wants = set(self.wants) - set(WANT_TYPES)
        if bad_wants:
            raise ValueError(f"unknown wants: {sorted(bad_wants)}")


@dataclass(frozen=True)
class Group:
    members: tuple[Member, ...]
    break_minutes: int
    needs_outlets: bool = False
    needs_table: bool = False
    unknown_is_unsafe: bool = True
    yesterday_eatery_id: str | None = None

    def __post_init__(self):
        if not MIN_MEMBERS <= len(self.members) <= MAX_MEMBERS:
            raise ValueError(f"a group needs {MIN_MEMBERS} to {MAX_MEMBERS} members")
        # Plan.picks will be keyed by member name, so duplicates would collide.
        names = [m.name.strip().lower() for m in self.members]
        if len(set(names)) != len(names):
            raise ValueError("member names must be unique")
        if not _is_int(self.break_minutes) or not MIN_BREAK <= self.break_minutes <= MAX_BREAK:
            raise ValueError(f"break_minutes must be a whole number from {MIN_BREAK} to {MAX_BREAK}")


@dataclass(frozen=True)
class Pick:
    """What one member orders. `paid` is stored, not recomputed, so scoring does
    not need to know whether this is a dish or a shared platter."""

    member: str
    item_id: str  # dish id or platter id
    kind: str  # "dish" or "platter"
    paid: int  # full dish price, or Platter.share_price(number of sharers)

    def __post_init__(self):
        if self.kind not in ("dish", "platter"):
            raise ValueError(f"kind must be 'dish' or 'platter', got {self.kind!r}")
        if not _is_int(self.paid) or self.paid < 1:
            raise ValueError("paid must be a whole number of pesos, at least 1")

    @classmethod
    def for_dish(cls, member: str, dish: Dish) -> "Pick":
        return cls(member, dish.id, "dish", dish.price)


@dataclass(frozen=True)
class Plan:
    """The decision the search makes: an eatery and one Pick per member.
    Everything else (cost, minutes, score) is derived from it."""

    eatery_id: str
    picks: tuple[Pick, ...]
