import csv
import json
import re
from pathlib import Path

CSV_PATH = Path("all_eateries.csv")
OUT_PATH = Path("data/eateries.json")

# 1. Condiments, sauces, plain rice, jars, and non-standalone add-ons to drop
DROP_PATTERN = re.compile(
    r"("
    r"\bgravy\b|\bketchup\b|\bcatsup\b|\bhot sauce\b|\bdipping sauce\b|"
    r"\bpepper sauce\b|\bbbq sauce\b|\bfillet sauce\b|\bala king sauce\b|"
    r"\bchicken oil\b|\bspiced vinegar\b|\btoyomansi\b|\bextra cheese\b|"
    r"\bjar palapa\b|\bpalapa bottle\b|\bpalapa \d+\s*ml\b|al palapa$|"
    r"extra palapa|extra plain rice|extra rice|^rice$|^java rice$|"
    r"kimchi foil pack|^egg$|^egg \(sunny side up\)$"
    r")",
    re.IGNORECASE,
)

# 2. Platter detection (family/group/bucket/party/box/pan/whole pizza) + default serves
PLATTER_RULES = [
    (re.compile(r"bucket of 20|for 8\b", re.I), 8),
    (re.compile(r"bucket of 15|party size|bm3|barkadahan meal 3", re.I), 6),
    (re.compile(r"8\s*-?\s*pc|8\s*pcs|bucket of 10|bm2|barkadahan meal 2", re.I), 5),
    (re.compile(r"6\s*-?\s*pc|6\s*pcs|bucket of 8|family|salu-salo|mcshare|large pan|triple deal|overload bundle", re.I), 4),
    (re.compile(r"4\s*-?\s*pc|bucket of 6|bucket combo|for 4\b|bm1|barkadahan meal 1|group combo|double deal|platter|box of 6|6 pies|brownie box|11 inches|12pcs chicken wings", re.I), 4),
    (re.compile(r"buddy|duo|double treat|double heat|bff|3 pies|buy1take1", re.I), 2),
]

DRINK_RE = re.compile(
    r"\b(coke|sprite|royal|pepsi|7-up|mountain dew|root beer|soda|juice|iced tea|"
    r"gulaman|water|coffee|americano|cappuccino|latte|mocha|macchiato|frappe|"
    r"oatmilk|milk tea|fruit tea|hot chocolate|chillerz|float|beverage|drink|"
    r"lemon zest|lychee sparkle|blueberry royale|imperial strawberry|strawberry|vanilla|blueberry)\b",
    re.I,
)

DESSERT_RE = re.compile(
    r"\b(mcflurry|sundae|pie|halo-halo|cake|brownie|revel bar|cassava|mango float|choco lava puff)\b",
    re.I,
)

SNACK_RE = re.compile(
    r"\b(fries|nuggets|shots|poppers|tenders|twister|burger|sandwich|croissant|bun|"
    r"toast|biscocho|bread|waffle|tteokbokki|rappokki|kimbap|lumpiang|siomai|"
    r"mashed potato|buttered corn|soup|macaroni salad|6\"|solo)\b",
    re.I,
)


def classify_item(name: str, raw_cat: str, is_platter: bool) -> str:
    # Drinks must be checked first, EXCEPT combo meals ("w/ Drink", "with Drink", "with FREE 1.5L Coke")
    is_combo_meal = bool(re.search(r"\b(w/|with)\s+.*drink|\bwith free\b|\bmeal\b|\bcombo\b|\bbucket\b|\bpan\b|\bpizza\b|\bfiesta\b", name, re.I))
    if not is_platter and not is_combo_meal and DRINK_RE.search(name):
        # Watch out for "Iced Coffee Cheesecake" vs "Mango Biscoff Frappe" -> frappe/iced coffee are drinks
        return "drink"
    if DESSERT_RE.search(name) and not re.search(r"meal|combo|palabok|chicken|burger", name, re.I):
        return "dessert"
    if is_platter:
        # Family pans, buckets, barkadahan meals, and 11" pizzas are meals; 3-6 pies/brownie box are desserts/snacks
        if re.search(r"pie|brownie", name, re.I):
            return "dessert"
        if re.search(r"bff fries", name, re.I):
            return "snack"
        return "meal"
    if re.search(r"rice|pater|spaghetti|palabok|lasagna|pasta|carbonara|alfredo|penne|ramyun|ramenami|noodles|bibimbap|bulgogi|katsudon|sisig|liempo|inasal|chickenjoy|steak|rendang|paklay|curry|wings|corned beef|tapa|longanisa|11 inches|9\"", name, re.I):
        return "meal"
    if SNACK_RE.search(name) or re.search(r"snack|side|bread|pastry|fries", raw_cat, re.I):
        return "snack"
    return "meal"


def detect_platter(name: str, raw_cat: str, price: int) -> int | None:
    # Single-person items with "6-pc Chicken McNuggets" are snacks, not platters
    if re.search(r"nuggets|shots|tenders|siomai|lumpia|hotdog", name, re.I) and price < 300:
        return None
    for pat, serves in PLATTER_RULES:
        if pat.search(name) or pat.search(raw_cat):
            return serves
    if price > 1000:
        return 4
    return None


def main() -> None:
    eateries_map: dict[str, dict] = {}
    seen_names: dict[str, set[str]] = {}
    dropped, deduped, platters_count, dishes_count = 0, 0, 0, 0

    with CSV_PATH.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            eid = row["eatery_id"].strip()
            name = " ".join(row["dish_name"].split())
            raw_cat = (row["category"] or "").strip()
            price = round(float(row["price"].replace("₱", "").replace(",", "").strip()))

            if eid not in eateries_map:
                eateries_map[eid] = {
                    "id": eid,
                    "name": row["eatery_name"].strip(),
                    "walk_minutes": int(row["walk_minutes"]),
                    "halal_signage_observed": row["halal_signage_observed"].strip().lower() == "true",
                    "has_outlets": row["has_outlets"].strip().lower() == "true",
                    "wait_minutes": int(row["wait_minutes"]),
                    "eat_minutes": int(row["eat_minutes"]),
                    "last_verified": row["last_verified"].strip(),
                    "dishes": [],
                    "platters": [],
                }
                seen_names[eid] = set()

            # Drop condiments, sauces, plain rice, jars
            if DROP_PATTERN.search(name):
                dropped += 1
                continue

            # Deduplicate repeated Foodpanda featured items within the same eatery
            norm_key = name.lower()
            if norm_key in seen_names[eid]:
                deduped += 1
                continue
            seen_names[eid].add(norm_key)

            serves = detect_platter(name, raw_cat, price)
            is_platter = serves is not None
            category = classify_item(name, raw_cat, is_platter)

            item_id = f"{eid}-{'p' if is_platter else 'd'}-{row['dish_id'].strip()}"
            if is_platter:
                eateries_map[eid]["platters"].append({
                    "id": item_id,
                    "name": name,
                    "price": price,
                    "serves": serves,
                    "category": category,
                })
                platters_count += 1
            else:
                eateries_map[eid]["dishes"].append({
                    "id": item_id,
                    "name": name,
                    "price": price,
                    "category": category,
                })
                dishes_count += 1

    payload = {"schema_version": 1, "eateries": list(eateries_map.values())}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(payload['eateries'])} eateries -> {OUT_PATH}")
    print(f"Kept {dishes_count} dishes, {platters_count} platters | Dropped {dropped} condiments/extras, {deduped} duplicates")


if __name__ == "__main__":
    main()