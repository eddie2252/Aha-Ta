"""Stage 1: the hard filter. Pure functions, no Flask, no randomness.

For every eatery it answers two things:
  1. Which dishes may each member order here? (`options`)
  2. If the eatery is out, why? (`reasons`, one line each, worst first)

Rules (plan.md section 4, contract.md section 2):
  - time:    walk there + wait + eat + walk back <= break minutes
  - halal:   a member who needs halal rules out eateries with no halal signage
  - meal:    a drink is never a valid pick (decided in step 3)
  - wants:   a member who ticked meal / snack / dessert only gets those; nothing
             ticked means meal (rice or noodles). Tick all three for anything but a drink.
  - allergy: a dish with `contains` is out; `unknown` is out too unless the
             group turned unknown_is_unsafe off
  - budget:  price <= the member's budget

Platters (allow_platters=True, off by default): a member may instead join a shared
platter. The filter keeps, per member, the platters they can eat (wants, allergens)
and could afford with the most sharers possible. If someone can only order a platter,
the eatery is valid only when a real sharing group exists (2 to `serves` people who
can each eat it and afford the split); that is checked exactly, by search.

Run a demo from the project root:
    python -m engine.hard_filter
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .data_loader import SAMPLE_PATH, load_eateries
from .models import MIN_SHARERS, WANT_CATEGORIES, WANT_TYPES, Dish, Eatery, Group, Member, Platter

# One pick per member means a drink-only pick can never be valid, so drinks are
# never selectable. If drinks ever become add-ons to a main, change it here.
NON_MEAL_CATEGORIES = frozenset({"drink"})


def is_meal(item: Dish | Platter) -> bool:
    return item.category not in NON_MEAL_CATEGORIES


@dataclass(frozen=True)
class Reason:
    cause: str  # short label, e.g. "Peer 2's budget"; also the key for "most limiting"
    text: str  # one line for the result screen


@dataclass(frozen=True)
class EateryCheck:
    eatery: Eatery
    options: dict[str, tuple[Dish, ...]]  # member name -> dishes they may order here
    reasons: tuple[Reason, ...]  # empty means the eatery is valid
    unknown_dropped: int  # (member, dish or platter) pairs removed ONLY because a tag was unknown
    platter_options: dict[str, tuple[Platter, ...]] = field(default_factory=dict)  # empty unless allow_platters

    @property
    def valid(self) -> bool:
        return not self.reasons

    @property
    def primary_reason(self) -> Reason | None:
        return self.reasons[0] if self.reasons else None


@dataclass(frozen=True)
class FilterResult:
    checks: tuple[EateryCheck, ...]

    @property
    def valid_checks(self) -> tuple[EateryCheck, ...]:
        return tuple(c for c in self.checks if c.valid)

    @property
    def has_plan(self) -> bool:
        return any(c.valid for c in self.checks)

    @property
    def most_limiting(self) -> tuple[str, int] | None:
        """The cause that knocked out the most eateries, as (label, count).

        Each cause counts once per eatery. Ties go to the cause seen first.
        Only meaningful when no eatery is valid. Note it counts causes, not
        "would fixing this alone rescue the eatery": an eatery with two causes
        adds one to each.
        """
        counts: dict[str, int] = {}
        for check in self.checks:
            for cause in dict.fromkeys(r.cause for r in check.reasons):
                counts[cause] = counts.get(cause, 0) + 1
        if not counts:
            return None
        label = max(counts, key=counts.get)  # max() keeps the first of equal counts
        return label, counts[label]


def _wanted(item: Dish | Platter, member: Member) -> bool:
    return any(item.category in WANT_CATEGORIES[w] for w in member.effective_wants)


def _allergen_status(item: Dish | Platter, member: Member, unknown_is_unsafe: bool) -> str:
    """'contains', 'unknown' (dropped only because of unknown tags), or 'ok'."""
    tags = [item.allergens.get(a, "unknown") for a in member.allergies]
    if "contains" in tags:
        return "contains"
    if unknown_is_unsafe and "unknown" in tags:
        return "unknown"
    return "ok"


def _member_options(
    meals: tuple[Dish, ...], member: Member, unknown_is_unsafe: bool
) -> tuple[tuple[Dish, ...], Reason | None, int]:
    """Dishes this member may order, a Reason if there are none, unknown-dropped count."""
    wanted = tuple(d for d in meals if _wanted(d, member))
    if not wanted:
        listed = " or ".join(w for w in WANT_TYPES if w in member.effective_wants)
        default = "" if member.wants else " (the default)"
        reason = Reason(
            f"{member.name}'s food choice", f"{member.name} wants {listed}{default} and there is none here"
        )
        return (), reason, 0

    safe: list[Dish] = []
    unknown_dropped = 0
    for dish in wanted:
        status = _allergen_status(dish, member, unknown_is_unsafe)
        if status == "ok":
            safe.append(dish)
        elif status == "unknown":
            unknown_dropped += 1

    if not safe:
        listed = ", ".join(sorted(member.allergies))
        note = " (unknown allergen info counts as unsafe)" if unknown_dropped else ""
        reason = Reason(f"{member.name}'s allergies", f"{member.name} has no dish free of {listed}{note}")
        return (), reason, unknown_dropped

    affordable = tuple(d for d in safe if d.price <= member.budget)
    if not affordable:
        cheapest = min(d.price for d in safe)
        reason = Reason(
            f"{member.name}'s budget",
            f"{member.name} has no dish within P{member.budget} (cheapest option: P{cheapest})",
        )
        return (), reason, unknown_dropped

    return affordable, None, unknown_dropped


def _member_platters(
    platters: tuple[Platter, ...], member: Member, group_size: int, unknown_is_unsafe: bool
) -> tuple[tuple[Platter, ...], int]:
    """Platters this member could join, and how many were dropped only for unknown tags.

    Affordability is judged at the best case: the most sharers the platter allows
    (and the group has). Whether that many people really share is the job of
    _sharing_possible and of the search."""
    options: list[Platter] = []
    unknown_dropped = 0
    for platter in platters:
        if not _wanted(platter, member):
            continue
        status = _allergen_status(platter, member, unknown_is_unsafe)
        if status == "unknown":
            unknown_dropped += 1
        elif status == "ok" and platter.share_price(min(platter.serves, group_size)) <= member.budget:
            options.append(platter)
    return tuple(options), unknown_dropped


def group_can_share(platter: Platter, sharers: list[str], budgets: dict[str, int]) -> bool:
    """The platter rule, in one place: 2 to `serves` sharers, each paying the
    split (rounded up) within their own budget. The filter and brute force both use it."""
    n = len(sharers)
    if not MIN_SHARERS <= n <= platter.serves:
        return False
    price = platter.share_price(n)
    return all(budgets[name] >= price for name in sharers)


def _sharing_possible(
    names: list[str],
    options: dict[str, tuple[Dish, ...]],
    platter_options: dict[str, tuple[Platter, ...]],
    budgets: dict[str, int],
) -> bool:
    """Can everyone be served? Members with no dish must join a platter; the others may
    order alone or join one (as fillers). Depth-first search over who joins what, stopping
    at the first arrangement where every platter in use passes group_can_share."""
    order = sorted(names, key=lambda n: bool(options[n]))  # platter-only members first
    platter_by_id = {p.id: p for n in names for p in platter_options[n]}
    sharers: dict[str, list[str]] = {}

    def place(i: int) -> bool:
        if i == len(order):
            return all(group_can_share(platter_by_id[pid], who, budgets) for pid, who in sharers.items() if who)
        name = order[i]
        if options[name] and place(i + 1):
            return True
        for platter in platter_options[name]:
            who = sharers.setdefault(platter.id, [])
            if len(who) < platter.serves:
                who.append(name)
                if place(i + 1):
                    return True
                who.pop()
        return False

    return place(0)


def check_eatery(eatery: Eatery, group: Group, allow_platters: bool = False) -> EateryCheck:
    reasons: list[Reason] = []

    if eatery.total_minutes > group.break_minutes:
        reasons.append(
            Reason(
                "the break length",
                f"{eatery.total_minutes} minutes is more than the {group.break_minutes}-minute break",
            )
        )

    halal_names: list[str] = []
    if not eatery.halal_signage_observed:
        halal_names = [m.name for m in group.members if m.halal_required]
        if halal_names:
            reasons.append(
                Reason(
                    "the halal requirement",
                    f"No halal signage observed (halal needed by {', '.join(halal_names)})",
                )
            )

    meals = tuple(d for d in eatery.dishes if is_meal(d))
    platters = tuple(p for p in eatery.platters if is_meal(p)) if allow_platters else ()
    if not meals and not platters:
        reasons.append(Reason("drink-only menus", "Only drinks on the menu, no meal"))

    options: dict[str, tuple[Dish, ...]] = {}
    platter_options: dict[str, tuple[Platter, ...]] = {}
    unknown_dropped = 0
    for member in group.members:
        options[member.name] = ()
        platter_options[member.name] = ()
        if member.name in halal_names or (not meals and not platters):
            continue  # already explained by a reason above
        dishes, reason, dropped = (
            _member_options(meals, member, group.unknown_is_unsafe) if meals else ((), None, 0)
        )
        shared, dropped_shared = _member_platters(
            platters, member, len(group.members), group.unknown_is_unsafe
        )
        options[member.name] = dishes
        platter_options[member.name] = shared
        unknown_dropped += dropped + dropped_shared
        if not dishes and not shared:
            reasons.append(
                reason or Reason(f"{member.name}'s options", f"{member.name} has no dish or platter they can order here")
            )

    # Someone who can only order a platter needs a real sharing group; check it exactly.
    platter_only = [n for n in options if not options[n] and platter_options[n]]
    if platter_only and not reasons:
        budgets = {m.name: m.budget for m in group.members}
        if not _sharing_possible([m.name for m in group.members], options, platter_options, budgets):
            reasons.append(
                Reason(
                    "sharing a platter",
                    f"{', '.join(platter_only)} can only order a shared platter, and no valid sharing group exists",
                )
            )

    return EateryCheck(eatery, options, tuple(reasons), unknown_dropped, platter_options)


def hard_filter(eateries: list[Eatery], group: Group, allow_platters: bool = False) -> FilterResult:
    return FilterResult(tuple(check_eatery(e, group, allow_platters) for e in eateries))


# ---------- terminal demo ----------


def _describe(group: Group) -> str:
    parts = []
    for m in group.members:
        extra = (
            (" halal" if m.halal_required else "")
            + (f" no {'/'.join(sorted(m.allergies))}" if m.allergies else "")
            + (f" wants {'/'.join(w for w in WANT_TYPES if w in m.wants)}" if m.wants else "")
        )
        parts.append(f"{m.name} P{m.budget}{extra}")
    return f"break {group.break_minutes} min | " + " | ".join(parts)


def _print_result(title: str, group: Group, eateries: list[Eatery]) -> None:
    result = hard_filter(eateries, group)
    print(f"{title}\n  {_describe(group)}")
    for check in result.checks:
        e = check.eatery
        if check.valid:
            print(f"  [ok]  {e.id} {e.name} ({e.total_minutes} min)")
            for name, dishes in check.options.items():
                print(f"          {name}: " + ", ".join(f"{d.name} P{d.price}" for d in dishes))
        else:
            print(f"  [out] {e.id} {e.name}: {check.primary_reason.text}")
    if not result.has_plan:
        label, count = result.most_limiting
        print(f"  No valid plan. Most limiting: {label} (ruled out {count} eateries)")
    print()


def main() -> int:
    eateries = load_eateries(SAMPLE_PATH)

    group1 = Group(
        members=(
            Member("Ejong", 75),
            Member("Peer 1", 60, halal_required=True),
            Member("Peer 2", 55, allergies=frozenset({"shellfish"})),
        ),
        break_minutes=50,
    )
    group2 = Group(
        members=(
            Member("Ejong", 75),
            Member("Peer 1", 60, halal_required=True),
            Member("Peer 2", 25, allergies=frozenset({"shellfish"})),
        ),
        break_minutes=50,
    )
    _print_result("GROUP 1 (a plan exists)", group1, eateries)
    _print_result("GROUP 2 (no valid plan)", group2, eateries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
