"""An independent check that a plan obeys every hard rule (plan.md section 1: 0 violations).

It does not call hard_filter or any search. It re-derives each rule from the raw eatery data,
so a bug in the filter cannot hide itself. It returns plain-English problems; an empty list
means the plan is valid.
"""
from __future__ import annotations

from .models import WANT_CATEGORIES, Eatery, Group, Plan


def plan_violations(plan: Plan, eateries: list[Eatery], group: Group) -> list[str]:
    eatery = next((e for e in eateries if e.id == plan.eatery_id), None)
    if eatery is None:
        return [f"eatery {plan.eatery_id!r} does not exist"]

    problems: list[str] = []
    members = {m.name: m for m in group.members}
    if sorted(p.member for p in plan.picks) != sorted(members):
        problems.append("a plan needs exactly one pick per member")
    if eatery.total_minutes > group.break_minutes:
        problems.append(f"{eatery.total_minutes} minutes is more than the {group.break_minutes}-minute break")
    if not eatery.halal_signage_observed:
        for m in group.members:
            if m.halal_required:
                problems.append(f"{m.name} needs halal but {eatery.name} has no halal signage")

    dishes = {d.id: d for d in eatery.dishes}
    platters = {p.id: p for p in eatery.platters}
    sharers: dict[str, int] = {}
    for pick in plan.picks:
        if pick.kind == "platter":
            sharers[pick.item_id] = sharers.get(pick.item_id, 0) + 1

    reported: set[str] = set()  # say "wrong number of sharers" once per platter, not once per sharer
    for pick in plan.picks:
        member = members.get(pick.member)
        if member is None:
            problems.append(f"{pick.member} is not in the group")
            continue
        if pick.kind == "dish":
            item = dishes.get(pick.item_id)
            if item is None:
                problems.append(f"{member.name}: {pick.item_id} is not a dish at {eatery.name}")
                continue
            if pick.paid != item.price:
                problems.append(f"{member.name} pays P{pick.paid} for a P{item.price} dish")
        else:
            item = platters.get(pick.item_id)
            if item is None:
                problems.append(f"{member.name}: {pick.item_id} is not a platter at {eatery.name}")
                continue
            n = sharers[item.id]
            if not 2 <= n <= item.serves and item.id not in reported:
                reported.add(item.id)
                problems.append(f"{item.name} has {n} sharers but needs 2 to {item.serves}")
            split = -(-item.price // n)  # rounded up, written out here on purpose (not Platter.share_price)
            if pick.paid != split:
                problems.append(f"{member.name} pays P{pick.paid} but the split should be P{split}")

        if pick.paid > member.budget:
            problems.append(f"{member.name} pays P{pick.paid} with a budget of P{member.budget}")
        if item.category == "drink":
            problems.append(f"{member.name}: a drink is never a valid pick ({item.name})")
        elif not any(item.category in WANT_CATEGORIES[w] for w in member.effective_wants):
            problems.append(f"{member.name}: {item.name} is a {item.category}; {item.category} is not what they asked for")
        for allergen in sorted(member.allergies):
            tag = item.allergens.get(allergen, "unknown")
            if tag == "contains":
                problems.append(f"{member.name}: {item.name} is tagged contains for {allergen}")
            elif tag == "unknown" and group.unknown_is_unsafe:
                problems.append(f"{member.name}: {item.name} is tagged unknown for {allergen}, and unknown counts as unsafe")
    return problems
