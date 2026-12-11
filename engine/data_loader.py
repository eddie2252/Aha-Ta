"""Load and validate eatery data.

The data is collected by hand, so the loader reports EVERY problem in one go
(with a path like eateries[2].dishes[1].price) instead of stopping at the first.

Run it from the project root:
    python -m engine.data_loader                 # loads the fake sample file
    python -m engine.data_loader data/eateries.json
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

from .models import (
    ALLERGEN_STATES,
    ALLERGENS,
    CATEGORIES,
    MAX_MEMBERS,
    MIN_SHARERS,
    Dish,
    Eatery,
    Platter,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SAMPLE_PATH = DATA_DIR / "eateries.sample.json"  # FAKE, for development
REAL_PATH = DATA_DIR / "eateries.json"  # collected in person

SCHEMA_VERSION = 1
MAX_DISH_PRICE = 1000
MAX_PLATTER_PRICE = 3000

_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_MISSING = object()


class DataError(ValueError):
    """Eatery data is invalid. `.problems` holds every issue found."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        listed = "\n  ".join(problems)
        super().__init__(f"{len(problems)} problem(s) in eatery data:\n  {listed}")


class _Problems:
    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, path: str, message: str) -> None:
        self.items.append(f"{path}: {message}")


# ---------- small field readers (record a problem, return a dummy) ----------
# After any problem is recorded the final result is discarded and DataError is
# raised, so the dummy values never leak out.


def _field(raw: dict, key: str, path: str, p: _Problems):
    if key not in raw:
        p.add(f"{path}.{key}", "missing")
        return _MISSING
    return raw[key]


def _int(raw: dict, key: str, path: str, p: _Problems, lo: int, hi: int) -> int:
    value = _field(raw, key, path, p)
    if value is _MISSING:
        return lo
    if isinstance(value, bool) or not isinstance(value, int):
        p.add(f"{path}.{key}", f"must be a whole number, got {value!r}")
        return lo
    if not lo <= value <= hi:
        p.add(f"{path}.{key}", f"must be between {lo} and {hi}, got {value}")
        return lo
    return value


def _bool(raw: dict, key: str, path: str, p: _Problems) -> bool:
    value = _field(raw, key, path, p)
    if value is _MISSING:
        return False
    if not isinstance(value, bool):
        p.add(f"{path}.{key}", f"must be true or false, got {value!r}")
        return False
    return value


def _text(raw: dict, key: str, path: str, p: _Problems) -> str:
    value = _field(raw, key, path, p)
    if value is _MISSING:
        return ""
    if not isinstance(value, str) or not value.strip():
        p.add(f"{path}.{key}", f"must be non-empty text, got {value!r}")
        return ""
    return value.strip()


def _id(raw: dict, path: str, p: _Problems) -> str:
    value = _field(raw, "id", path, p)
    if value is _MISSING:
        return ""
    if not isinstance(value, str) or not _ID_RE.match(value):
        p.add(f"{path}.id", f"must be letters, digits, - or _ only, got {value!r}")
        return ""
    return value


def _choice(raw: dict, key: str, path: str, p: _Problems, allowed: tuple[str, ...]) -> str:
    value = _field(raw, key, path, p)
    if value is _MISSING:
        return allowed[0]
    if value not in allowed:
        p.add(f"{path}.{key}", f"must be one of {', '.join(allowed)}; got {value!r}")
        return allowed[0]
    return value


def _date(raw: dict, key: str, path: str, p: _Problems) -> date:
    value = _field(raw, key, path, p)
    if value is _MISSING:
        return date.min
    try:
        if not isinstance(value, str):
            raise ValueError
        return date.fromisoformat(value)
    except ValueError:
        p.add(f"{path}.{key}", f"must be a date like 2026-12-01, got {value!r}")
        return date.min


def _no_unknown_keys(raw: dict, allowed: set[str], path: str, p: _Problems) -> None:
    for key in raw:
        if key not in allowed:
            p.add(f"{path}.{key}", "unknown field (typo?)")


def _allergens(raw: dict, path: str, p: _Problems) -> dict[str, str]:
    given = raw.get("allergens", {})
    if not isinstance(given, dict):
        p.add(f"{path}.allergens", "must be an object")
        given = {}
    for key, value in given.items():
        if key not in ALLERGENS:
            p.add(f"{path}.allergens.{key}", f"unknown allergen; use {', '.join(ALLERGENS)}")
        elif value not in ALLERGEN_STATES:
            p.add(f"{path}.allergens.{key}", f"must be one of {', '.join(ALLERGEN_STATES)}; got {value!r}")
    # A tag nobody recorded is "unknown", never "none": incomplete data fails safe.
    return {a: given[a] if given.get(a) in ALLERGEN_STATES else "unknown" for a in ALLERGENS}


# ---------- record parsers ----------


def _dish(raw, path: str, p: _Problems) -> Dish | None:
    if not isinstance(raw, dict):
        p.add(path, "must be an object")
        return None
    _no_unknown_keys(raw, {"id", "name", "price", "category", "allergens"}, path, p)
    return Dish(
        id=_id(raw, path, p),
        name=_text(raw, "name", path, p),
        price=_int(raw, "price", path, p, 1, MAX_DISH_PRICE),
        category=_choice(raw, "category", path, p, CATEGORIES),
        allergens=_allergens(raw, path, p),
    )


def _platter(raw, path: str, p: _Problems) -> Platter | None:
    if not isinstance(raw, dict):
        p.add(path, "must be an object")
        return None
    _no_unknown_keys(raw, {"id", "name", "price", "serves", "category", "allergens"}, path, p)
    return Platter(
        id=_id(raw, path, p),
        name=_text(raw, "name", path, p),
        price=_int(raw, "price", path, p, 1, MAX_PLATTER_PRICE),
        serves=_int(raw, "serves", path, p, MIN_SHARERS, MAX_MEMBERS),
        category=_choice(raw, "category", path, p, CATEGORIES),
        allergens=_allergens(raw, path, p),
    )


_EATERY_KEYS = {
    "id", "name", "walk_minutes", "halal_signage_observed", "has_tables",
    "has_outlets", "wait_minutes", "eat_minutes", "last_verified", "dishes", "platters",
}


def _eatery(raw, path: str, p: _Problems) -> Eatery | None:
    if not isinstance(raw, dict):
        p.add(path, "must be an object")
        return None
    _no_unknown_keys(raw, _EATERY_KEYS, path, p)

    dishes: list[Dish] = []
    raw_dishes = raw.get("dishes")
    if not isinstance(raw_dishes, list) or not raw_dishes:
        p.add(f"{path}.dishes", "must be a non-empty list")
    else:
        for i, item in enumerate(raw_dishes):
            dish = _dish(item, f"{path}.dishes[{i}]", p)
            if dish:
                dishes.append(dish)

    platters: list[Platter] = []
    raw_platters = raw.get("platters", [])
    if not isinstance(raw_platters, list):
        p.add(f"{path}.platters", "must be a list (or left out)")
    else:
        for i, item in enumerate(raw_platters):
            platter = _platter(item, f"{path}.platters[{i}]", p)
            if platter:
                platters.append(platter)

    # Plan.picks refers to "dish id or platter id", so ids must not clash.
    seen: set[str] = set()
    for item in (*dishes, *platters):
        if item.id and item.id in seen:
            p.add(path, f"duplicate dish/platter id {item.id!r}")
        seen.add(item.id)

    return Eatery(
        id=_id(raw, path, p),
        name=_text(raw, "name", path, p),
        walk_minutes=_int(raw, "walk_minutes", path, p, 0, 60),
        halal_signage_observed=_bool(raw, "halal_signage_observed", path, p),
        has_tables=_bool(raw, "has_tables", path, p),
        has_outlets=_bool(raw, "has_outlets", path, p),
        wait_minutes=_int(raw, "wait_minutes", path, p, 0, 120),
        eat_minutes=_int(raw, "eat_minutes", path, p, 1, 120),
        last_verified=_date(raw, "last_verified", path, p),
        dishes=tuple(dishes),
        platters=tuple(platters),
    )


# ---------- public API ----------


def parse_eateries(data) -> list[Eatery]:
    """Validate already-parsed JSON (a dict) and return Eatery objects."""
    if not isinstance(data, dict):
        raise DataError(["root: must be an object with 'schema_version' and 'eateries'"])

    p = _Problems()
    _no_unknown_keys(data, {"schema_version", "eateries"}, "root", p)
    if data.get("schema_version") != SCHEMA_VERSION:
        p.add("root.schema_version", f"expected {SCHEMA_VERSION}, got {data.get('schema_version')!r}")

    eateries: list[Eatery] = []
    raw_list = data.get("eateries")
    if not isinstance(raw_list, list) or not raw_list:
        p.add("root.eateries", "must be a non-empty list")
    else:
        for i, item in enumerate(raw_list):
            eatery = _eatery(item, f"eateries[{i}]", p)
            if eatery:
                eateries.append(eatery)

    ids = [e.id for e in eateries if e.id]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        p.add("root.eateries", f"duplicate eatery id {dup!r}")

    if p.items:
        raise DataError(p.items)
    return eateries


def load_eateries(path: str | Path) -> list[Eatery]:
    """Read a JSON file and return validated Eatery objects.

    The path is required on purpose: there is no silent fallback from the
    real file to the fake sample file, so fake data can't pass as real.
    """
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise DataError([f"{path.name}: not valid JSON (line {e.lineno}, column {e.colno}): {e.msg}"]) from e
    return parse_eateries(data)


# ---------- terminal demo ----------


def main(argv: list[str]) -> int:
    path = Path(argv[0]) if argv else SAMPLE_PATH
    try:
        eateries = load_eateries(path)
    except FileNotFoundError:
        print(f"File not found: {path}")
        return 1
    except DataError as e:
        print(e)
        return 1

    print(f"Loaded {len(eateries)} eateries from {path.name}\n")
    print(f"{'id':<4} {'name':<18} {'mins':>4} {'halal':<5} {'dishes':>6} {'platters':>8}  verified")
    unknown_tags = total_tags = 0
    for e in eateries:
        print(
            f"{e.id:<4} {e.name:<18} {e.total_minutes:>4} {'yes' if e.halal_signage_observed else 'no':<5} "
            f"{len(e.dishes):>6} {len(e.platters):>8}  {e.last_verified}"
        )
        for item in (*e.dishes, *e.platters):
            total_tags += len(item.allergens)
            unknown_tags += sum(v == "unknown" for v in item.allergens.values())
    print(f"\nAllergen tags marked unknown: {unknown_tags} of {total_tags}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
