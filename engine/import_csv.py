"""Turn the Foodpanda-scraped all_eateries.csv into data/eateries.json (schema_version 1) and say what was lost.

    python -m engine.import_csv path/to/all_eateries.csv

Writes data/eateries.json, results/import_report.txt, results/import_review.csv (every row and what it
became: read it), results/needs_serves.csv (family meals whose size the name does not state).

Rules worth knowing:
  - Category is a keyword guess on the dish name (the CSV categories are too messy to trust).
  - Family / group / bucket items become platters, but only when the name states how many it feeds
    ("for 4", "w/ 3 Rice", "Buddy", "Duo"), or data/serves.csv (eatery_id,dish_id,serves) says so.
    A made-up `serves` would change what each sharer pays, so nothing is guessed.
  - Allergens come from dish-name keywords and only ever say "contains". A name cannot prove a dish is
    free of an allergen, so "none" is only ever written from data/allergens.csv, which you fill in from
    what the vendor told you (eatery_id,dish_id,peanuts,shellfish,egg,fish,milk,gluten; each cell is
    contains, none, unknown or blank). Blank cells keep the name-based guess. Everything else is "unknown".
    results/allergens_template.csv lists the small-menu eateries (10 dishes or fewer) ready to fill in.
  - Add-ons, sauces, condiments and over-P500 single dishes are dropped (no one's budget can order them).
  - Measured values live in data/eatery_overrides.csv (eatery_id,walk_minutes,wait_minutes,eat_minutes,
    halal_signage_observed,has_outlets,last_verified). Every cell is optional; a non-blank cell replaces the
    Foodpanda value for that eatery, a blank one keeps it. results/eatery_overrides_template.csv lists every
    eatery with its current values: delete the cells you did not measure, save it as data/eatery_overrides.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

MAX_BUDGET = 500  # models.MAX_BUDGET: a single dish dearer than this can never be ordered
MAX_PLATTER_PRICE = 3000  # data_loader.MAX_PLATTER_PRICE
MIN_SERVES, MAX_SERVES = 2, 10  # models.MIN_SHARERS, models.MAX_MEMBERS
CATEGORIES = ("rice", "noodles", "main", "snack", "dessert", "drink")
ALLERGENS = ("peanuts", "shellfish", "egg", "fish", "milk", "gluten")
TIME_FIELDS = ("walk_minutes", "wait_minutes", "eat_minutes")
BOOL_FIELDS = ("halal_signage_observed", "has_outlets")
OVERRIDE_FIELDS = (*TIME_FIELDS, *BOOL_FIELDS, "last_verified")

ADDON_CAT = re.compile(r"add[- ]?ons?|extras?", re.I)
ADDON_NAME = re.compile(
    r"^(extra|add)\b|^(plain |steamed )?rice$|\bgravy\b|\bsauce\b|^egg\b|palapa|chicken oil|toyomansi|foil pack|dipping", re.I
)
SHARE_CAT = re.compile(r"group|family|party|barkada|bucket|sharing", re.I)
SHARE_NAME = re.compile(
    r"family|party|bucket|barkada|sharing|mcshare|bundle|\bfor \d|feast|buddy fiesta|\bpan\b|platter|"
    r"slices|inch|\bduo\b|\btrio\b|buy ?1 ?take ?1|overload|solb-sarap",
    re.I,
)
SERVES = (  # (pattern, fixed serves or None to read group 1)
    (re.compile(r"\bfor (\d+)\b", re.I), None),
    (re.compile(r"\bw(?:/|ith) (\d+) rice", re.I), None),
    (re.compile(r"buddy fiesta|buy ?1 ?take ?1|\bduo\b", re.I), 2),
    (re.compile(r"\btrio\b", re.I), 3),
)
DRINK_NAME = re.compile(
    r"\b(iced|latte|coffee|americano|macchiato|mocha|frappe|espresso|cappuccino|soda|juice|lemonade|"
    r"milkshake|pepsi|coke|sprite|mismo|water|mcfloat|float|tea|root beer|cocoa|chillerz)\b",
    re.I,
)
NOT_DRINK = re.compile(r"\b(bun|bread|pie|cake)\b", re.I)
DRINK_CAT = re.compile(r"drink|beverage|inumin|coffee|soda|series|frappe|cream based|latte|^tea|fruit tea", re.I)
DESSERT = re.compile(r"mcflurry|sundae|brownie|halo-halo|peach mango|\bcake\b|revel|waffle|dessert|ice cream", re.I)
NOODLES = re.compile(r"pasta|spaghetti|palabok|lasagna|noodle|ramyun|ramen|carbonara|penne|jajangmyeon|ramenami", re.I)
RICE = re.compile(r"\brice\b|silog|bowl|bibimbap|bokkeum", re.I)
MEAL_WORD = re.compile(r"\bmeal\b|\bset\b|\bw/|\bwith (fries|drink|rice)|\bcombo\b|solo|steak|burger", re.I)
SNACK_NAME = re.compile(r"fries|poptato|nuggets|poppers|bites|sticks|shots|sandwich|croissant|\bbun\b|bread|kimbap|lumpia|\bpie\b|salad|wings|tenders", re.I)
SNACK_CAT = re.compile(r"snack|side|fries|bread|pastr", re.I)

# "contains" if the NAME says so (over-tagging only removes options, which is the safe direction).
ALLERGEN_WORDS = {
    a: re.compile(rx, re.I)
    for a, rx in {
        "milk": r"cheese|cheesy|cream|crema|milk|latte|mcflurry|sundae|ice cream|halo-halo|alfredo|carbonara|mozzarella|frappe|float|shake|mocha|cappuccino|butter|yogurt",
        "egg": r"\begg|silog|mayo|carbonara|waffle|pancake",
        "peanuts": r"peanut|satay",
        "fish": r"\bfish\b|tuna|bangus|salmon|anchov",
        "shellfish": r"shrimp|prawn|crab|seafood|squid|calamari|hipon",
        "gluten": r"pasta|spaghetti|palabok|lasagna|noodle|ramen|ramyun|pizza|burger|\bbun\b|bread|sandwich|croissant|toast|\bpie\b|waffle|pancake|twister|wrap|nuggets|poppers|tenders|crispy|breaded|katsu|chickenjoy|fried chicken|\bcake\b|brownie|lumpia|penne|carbonara",
    }.items()
}


def peso(text: str) -> int:
    return math.ceil(float(text.replace("₱", "").replace(",", "")))  # round UP, like Platter.share_price


def base_category(name: str, cat: str) -> str:
    if name.strip().casefold() in {
        "lemon zest",
        "lychee sparkle",
        "blueberry royale",
        "imperial strawberry",
    }:
        return "drink"

    if re.search(r"ala carte|a la carte", name, re.I):
        return "snack"
    if DRINK_NAME.search(name) and not NOT_DRINK.search(name):
        return "drink"
    if DESSERT.search(name):
        return "dessert"
    if DRINK_CAT.search(cat) and not MEAL_WORD.search(name):
        return "drink"
    if NOODLES.search(name):
        return "noodles"
    if RICE.search(name):
        return "rice"
    if MEAL_WORD.search(name):
        return "main"
    if SNACK_NAME.search(name) or SNACK_CAT.search(cat):
        return "snack"
    return "main"

def stated_serves(name: str) -> int | None:
    for rx, fixed in SERVES:
        m = rx.search(name)
        if m:
            return fixed or int(m.group(1))
    return None


def allergens(name: str) -> dict[str, str]:
    return {a: "contains" for a, rx in ALLERGEN_WORDS.items() if rx.search(name)}


def override_value(key: str, text: str):
    if key in BOOL_FIELDS:
        assert text.lower() in ("true", "false"), f"{key}: use true or false, got {text!r}"
        return text.lower() == "true"
    if key == "last_verified":
        date.fromisoformat(text)
        return text
    return int(text)


def check(e: dict) -> None:
    """Mirrors data_loader's rules, so a bad import fails here and not later."""
    assert re.fullmatch(r"[A-Za-z0-9_-]+", e["id"]) and e["name"].strip(), e["id"]
    assert 0 <= e["walk_minutes"] <= 60 and 0 <= e["wait_minutes"] <= 120 and 1 <= e["eat_minutes"] <= 120, e["id"]
    assert e["dishes"], f"{e['id']} has no dishes"
    ids = [i["id"] for i in (*e["dishes"], *e.get("platters", []))]
    assert len(ids) == len(set(ids)), f"duplicate dish/platter id in {e['id']}"
    for d in e["dishes"]:
        assert 1 <= d["price"] <= 1000 and d["category"] in CATEGORIES, (e["id"], d)
    for p in e.get("platters", []):
        assert 1 <= p["price"] <= MAX_PLATTER_PRICE and MIN_SERVES <= p["serves"] <= MAX_SERVES, (e["id"], p)
        assert p["category"] in CATEGORIES and p["category"] != "drink", (e["id"], p)
    for i in (*e["dishes"], *e.get("platters", [])):
        assert set(i["allergens"]) <= set(ALLERGENS), i


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args(argv)

    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    manual: dict[tuple[str, str], int] = {}
    manual_path = args.root / "data" / "serves.csv"
    if manual_path.exists():
        with manual_path.open(encoding="utf-8-sig", newline="") as f:
            manual = {(r["eatery_id"], r["dish_id"]): int(r["serves"]) for r in csv.DictReader(f) if r["serves"].strip()}

    tag_path = args.root / "data" / "allergens.csv"
    manual_tags: dict[tuple[str, str], dict[str, str]] = {}
    if tag_path.exists():
        with tag_path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                given = {a: r[a].strip().lower() for a in ALLERGENS if (r.get(a) or "").strip()}
                bad = {a: v for a, v in given.items() if v not in ("contains", "none", "unknown")}
                assert not bad, f"data/allergens.csv {r['eatery_id']}/{r['dish_id']}: {bad}"
                manual_tags[(r["eatery_id"], r["dish_id"])] = given

    by_eatery: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_eatery[r["eatery_id"]].append(r)

    overrides: dict[str, dict] = {}
    override_path = args.root / "data" / "eatery_overrides.csv"
    if override_path.exists():
        with override_path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                overrides[r["eatery_id"]] = {k: override_value(k, r[k].strip()) for k in OVERRIDE_FIELDS if (r.get(k) or "").strip()}
        unknown = set(overrides) - set(by_eatery)
        assert not unknown, f"data/eatery_overrides.csv has eatery ids not in the CSV: {sorted(unknown)}"

    def tags_for(eid: str, dish_id: str, name: str) -> dict[str, str]:
        return {**allergens(name), **manual_tags.get((eid, dish_id), {})}

    out, review, needs_serves = [], [], []
    skipped: Counter = Counter()
    stats: dict[str, dict] = {}
    for eid, rs in by_eatery.items():
        h = rs[0]
        dishes, platters, cats, seen = [], [], Counter(), set()  # seen: the CSV repeats a dish under several categories
        for r in rs:
            name, cat, price = r["dish_name"].strip(), r["category"], peso(r["price"])
            base = base_category(name, cat)
            what = None
            if (name.lower(), price) in seen:
                what = "skip:duplicate"
            elif ADDON_CAT.search(cat) or ADDON_NAME.search(name):
                what = "skip:addon"
            elif SHARE_CAT.search(cat) or SHARE_NAME.search(name):
                serves = manual.get((eid, r["dish_id"])) or stated_serves(name)
                if not serves or not MIN_SERVES <= serves <= MAX_SERVES:
                    what = "skip:serves"
                    needs_serves.append({"eatery_id": eid, "eatery": h["eatery_name"], "dish_id": r["dish_id"], "dish": name, "price": price, "serves": ""})
                elif base == "drink":
                    what = "skip:drink-platter"
                elif price > MAX_PLATTER_PRICE:
                    what = "skip:platter>3000"
                else:
                    platters.append({"id": f"p{r['dish_id']}", "name": name, "price": price, "serves": serves, "category": base, "allergens": tags_for(eid, r["dish_id"], name)})
                    what = f"platter({serves})"
            elif price > MAX_BUDGET:
                what = "skip:over500"
            else:
                dishes.append({"id": f"d{r['dish_id']}", "name": name, "price": price, "category": base, "allergens": tags_for(eid, r["dish_id"], name)})
                cats[base] += 1
                what = base
            seen.add((name.lower(), price))
            if what.startswith("skip"):
                skipped[(h["eatery_name"], what)] += 1
            review.append({"eatery": h["eatery_name"], "dish": name, "csv_category": cat, "price": price, "assigned": what})
        stats[h["eatery_name"]] = {"cats": cats, "platters": len(platters)}
        if not dishes:
            skipped[(h["eatery_name"], "eatery has no single dishes left")] += 1
            continue
        e = {
            "id": eid, "name": h["eatery_name"], "walk_minutes": int(h["walk_minutes"]),
            "halal_signage_observed": h["halal_signage_observed"].upper() == "TRUE",
            "has_outlets": h["has_outlets"].upper() == "TRUE",
            "wait_minutes": int(h["wait_minutes"]), "eat_minutes": int(h["eat_minutes"]),
            "last_verified": h["last_verified"], "dishes": dishes,
        }
        e.update(overrides.get(eid, {}))
        if platters:
            e["platters"] = platters
        check(e)
        out.append(e)

    data, results = args.root / "data", args.root / "results"
    data.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    (data / "eateries.json").write_text(json.dumps({"schema_version": 1, "eateries": out}, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, rs in (("import_review.csv", review), ("needs_serves.csv", needs_serves)):
        if rs:
            with (results / name).open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rs[0]))
                w.writeheader()
                w.writerows(rs)

    with (results / "eatery_overrides_template.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["eatery_id", "eatery", *OVERRIDE_FIELDS])
        w.writeheader()
        w.writerows({"eatery_id": e["id"], "eatery": e["name"], **{k: e[k] for k in OVERRIDE_FIELDS}} for e in out)

    small = [e for e in out if len(e["dishes"]) <= 10]
    template = []
    for e in small:
        for i in (*e["dishes"], *e.get("platters", [])):
            if i["category"] == "drink":
                continue  # drinks can never be picked, so their allergens never matter
            template.append({"eatery_id": e["id"], "eatery": e["name"], "dish_id": i["id"][1:], "dish": i["name"], "price": i["price"],
                             **{a: i["allergens"].get(a, "") for a in ALLERGENS}})
    if template:
        with (results / "allergens_template.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(template[0]))
            w.writeheader()
            w.writerows(template)
    tags = Counter(v for e in out for i in (*e["dishes"], *e.get("platters", [])) for v in i["allergens"].values())
    items = sum(len(e["dishes"]) + len(e.get("platters", [])) for e in out)
    L = [f"{len(rows)} csv rows, {len(by_eatery)} eateries -> {len(out)} eateries, {sum(len(e['dishes']) for e in out)} dishes, {sum(len(e.get('platters', [])) for e in out)} platters", ""]
    L.append("PER EATERY  (meals = rice/noodles/main singles, the default 'wants meal'; platters = family meals with a known size)")
    L.append(f"{'eatery':<32}{'dish':>5}{'plat':>5}{'addon':>6}{'noSrv':>6}{'>500':>5}  {'meals':>5} {'<=60':>5} {'<=100':>6} {'<=150':>6} {'cheapest':>9}")
    for e in out:
        n = e["name"]
        meals = sorted(d["price"] for d in e["dishes"] if d["category"] in ("rice", "noodles", "main"))
        L.append(
            f"{n[:31]:<32}{len(e['dishes']):>5}{len(e.get('platters', [])):>5}{skipped[(n, 'skip:addon')]:>6}{skipped[(n, 'skip:serves')]:>6}{skipped[(n, 'skip:over500')]:>5}"
            f"  {len(meals):>5} {sum(p <= 60 for p in meals):>5} {sum(p <= 100 for p in meals):>6} {sum(p <= 150 for p in meals):>6} {('P%d' % meals[0]) if meals else '-':>9}"
        )
    L += ["", f"ALLERGEN TAGS written: contains {tags['contains']}, none {tags['none']} (only from data/allergens.csv), unknown set explicitly {tags['unknown']}; every missing tag loads as unknown. {len(manual_tags)} items have overrides, {items} items total"]
    L.append("small-menu eateries in results/allergens_template.csv: " + (", ".join(e["name"] for e in small) or "none"))
    L.append(f"family meals still without a size: {sum(v for (n, k), v in skipped.items() if k == 'skip:serves')} (results/needs_serves.csv; fill `serves`, save as data/serves.csv, rerun)")
    done = {e["id"]: overrides.get(e["id"], {}) for e in out}
    unmeasured = [e["name"] for e in out if not all(k in done[e["id"]] for k in TIME_FIELDS)]
    L += ["", f"OVERRIDES (data/eatery_overrides.csv): {sum(len(v) for v in done.values())} fields overridden across {sum(bool(v) for v in done.values())} eateries",
          f"eateries still using unmeasured Foodpanda times ({len(unmeasured)} of {len(out)}): " + (", ".join(unmeasured) or "none")]
    L += ["", "FIXED INPUTS: eat_minutes " + str(sorted({e['eat_minutes'] for e in out})) + ", last_verified " + str(sorted({e['last_verified'] for e in out})) + ", outlets " + str(Counter(e['has_outlets'] for e in out))]
    L += ["", "ROUGH FEASIBILITY (time + at least one single meal within budget; NOT the real filter, ignores halal, allergies, platters)"]
    L.append(f"{'break':>6} " + " ".join(f"{'P%d' % b:>5}" for b in (40, 60, 80, 100, 150)))
    for brk in (30, 45, 60, 90):
        cells = []
        for b in (40, 60, 80, 100, 150):
            ok = sum(
                2 * e["walk_minutes"] + e["wait_minutes"] + e["eat_minutes"] <= brk
                and any(d["price"] <= b and d["category"] in ("rice", "noodles", "main") for d in e["dishes"])
                for e in out
            )
            cells.append(f"{ok:>5}")
        L.append(f"{brk:>6} " + " ".join(cells))
    L += ["", "Halal eateries: " + (", ".join(e["name"] for e in out if e["halal_signage_observed"]) or "none")]
    report = "\n".join(L)
    (results / "import_report.txt").write_text(report + "\n", encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
