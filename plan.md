# Ahata: Project Plan

A Genetic Algorithm "where should we eat?" recommender for MSU-IIT barkadas.
Status: planning. Items marked **(assumed)** are my defaults; change them if wrong.

## 1. Goal

Build a **working web app** where a group of MSU-IIT students enters their limits (budget, halal, allergies, break length) and gets one recommended plan: the eatery, what each person orders, cost, and time. The project also tests, with real measurements, whether a Genetic Algorithm is worth using compared with exact search, and at what problem size.

**The problem we solve:** in the group, no one decides where to eat, and each person has hard limits that a popular-places app ignores.

**Success looks like:**
- Enter a group, get a plan or a clear "no valid plan."
- 0 hard-rule violations across N random test groups (N >= 500).
- Benchmark table: GA vs brute force vs random search vs hill-climbing (quality gap, runtime, scaling).
- Small user test with 5 to 10 students.

## 2. Requirements (template filled in)

| Item | Decision |
|---|---|
| Target users | MSU-IIT students in a barkada (2 to 10 people) deciding where to eat during a class break |
| Core problem | Group decision paralysis plus conflicting hard limits |
| Feature 1 | Group setup form: budgets, halal, allergies, break length, optional "what I ate yesterday" |
| Feature 2 | Two-stage engine: hard filter, then GA that picks the eatery and each person's dish or shared platter |
| Feature 3 | Dashboard: eatery data view and GA vs baselines benchmark results |
| Stack | Python 3, Flask, Jinja, Bootstrap 5 (same as the queue app) |
| Authentication | No. No accounts; group input lives in the Flask session |
| Database | None for the MVP **(assumed)**. JSON files in `data/`. SQLite is the upgrade path if the course requires a database |
| API style | Server-rendered pages plus one JSON endpoint, `POST /api/recommend`, for testing |
| UI style | Minimal, mobile-first (students use phones during breaks) |
| Deployment | Local (`flask run`) **(assumed)**. A free host is optional and only needed if a live demo is required |

## 3. Scope

**In:** daily single-break recommendation, hard filter (halal, per-person budget, allergies, break time), GA, three baselines, yesterday's meal as one soft score, shareable platters (phase 2), benchmark runner, 3 screens.

**Out (do not build):** accounts, GPS or live maps, live prices, the weekly planner, learning from meal history, mobile app, in-person data collection.

**Data scope:** eatery data comes only from Foodpanda listings (13 eateries). Foodpanda shows no halal signage for most of them, so `halal_signage_observed` is true for one eatery and a halal member will usually get no plan. Allergen tags are inferred from dish names and only ever say `contains`; nothing is tagged `none`, so members with allergies need the unknown toggle off to get a plan. `eat_minutes` is a fixed 25 (assumed average), `last_verified` is the import date, and tables are not modelled (most eateries have them).

## 4. Architecture

```
Browser -> Flask routes (Jinja + Bootstrap)
              -> engine package (no Flask imports)
                   filter -> fitness -> ga / baselines
              -> data/eateries.json
```

Rule: the **engine is plain Python** and runs from the terminal and from tests. The web layer is thin. Build the engine first.

Engine steps:
1. **Stage 1, hard filter.** For each member, keep only dishes that pass: price <= budget, halal if required, no declared allergen (an `unknown` tag counts as unsafe), and not a drink (a drink alone is never a valid pick, so drinks are never selectable until an add-on model exists). An eatery is valid only if the time check passes and every member has at least one valid dish there.
   `walk_there + wait + eat + walk_back <= break_minutes`
2. If no eatery is valid, return "no valid plan" with the reasons.
3. **Stage 2, GA.** Chromosome = `[eatery, choice_member1, ..., choice_memberN]`, where a choice is an individual dish or a shared platter. A repair step keeps every choice valid for the chosen eatery and every platter within its sharer limits.
4. **Fitness** (soft only): walking time, tables/outlets, affordability (money left as a share of each member's budget, combined as average or worst-off member; deliberately a small weight, a tie-breaker), and the yesterday's-meal term (a penalty for repeating yesterday's eatery). Write the weights down and justify each.
5. Starting GA settings (tune later): population 50, generations 100, tournament size 3, crossover 0.8, mutation 0.1, elitism 2.

**Platter rules (proposed; built after the base path works):**
- A platter has `serves` (the most people who can share it) and a `price`. Each sharer pays `price / number of sharers`.
- Each member orders either one individual dish or joins exactly one platter.
- A platter needs at least 2 sharers and at most `serves`.
- Every sharer must be able to eat it: halal, allergens (with the unknown rule), their `wants` (a platter has a category like a dish, and a drink platter is never valid), and the cost per sharer within their budget.
- Why this matters: sharing changes everyone's cost, so one person's choice changes who else can afford or join. This links the members' choices, so the best dish per person can no longer be picked independently.

## 5. Folder structure

```
ahata/
  app/
    __init__.py          # create_app
    routes.py
    forms.py             # input validation
    templates/           # base, setup, result, dashboard
    static/
  engine/
    models.py            # Eatery, Dish, Member, Group, Plan
    data_loader.py
    hard_filter.py
    fitness.py
    ga.py
    baselines.py         # brute_force, random_search, hill_climb
    benchmark.py
  data/
    eateries.sample.json # FAKE data for development
    eateries.json        # real data, collected in person
  results/               # benchmark CSVs
  tests/
  plan.md
  requirements.txt
  README.md
```

Keep this in its own repo, not inside the CCC181 repo.

## 6. Data schema

**Eatery:** `id, name, walk_minutes` (from the gate), `halal_signage_observed` (bool), `has_tables, has_outlets, wait_minutes, eat_minutes, last_verified` (date), `dishes[]`, optional `platters[]` (each: `id, name, category, price` for the whole platter, `serves` = most sharers, `allergens`; each sharer pays the price divided by the number of sharers, rounded up to a whole peso)

**Dish:** `id, name, price, category` (rice, noodles, snack, dessert, drink; a drink is never a valid pick), `allergens` where each of `peanuts, shellfish, egg, fish, milk, gluten` is `contains`, `none`, or `unknown`

**Member:** `name, budget, halal_required, allergies[], wants[]` (wants: any of meal, snack, dessert; empty means meal only; tick all three for anything but a drink)

**Group:** `members[], break_minutes, needs_outlets, needs_table, unknown_is_unsafe`, optional `yesterday_eatery_id`

**Plan:** `eatery_id, picks{member: dish_id or platter_id}, sharing groups, cost_per_member, walk_minutes, total_minutes, score_breakdown, warnings[]`

Sample record (fake, for development only):

```json
{
  "id": "e1", "name": "SAMPLE Eatery A", "walk_minutes": 4,
  "halal_signage_observed": true, "has_tables": true, "has_outlets": false,
  "wait_minutes": 8, "eat_minutes": 15, "last_verified": "2026-12-01",
  "dishes": [
    {"id": "d1", "name": "SAMPLE rice meal", "price": 55, "category": "rice",
     "allergens": {"peanuts": "none", "shellfish": "unknown", "egg": "contains",
                   "fish": "none", "milk": "none", "gluten": "unknown"}}
  ]
}
```

All sample names and values are fake. Real halal and allergen data must be collected in person and labeled "observed."

## 7. Backend routes

| Route | Purpose |
|---|---|
| `GET /` | redirect to `/setup` |
| `GET/POST /setup` | form; on valid POST, run the engine and redirect to `/result` |
| `GET /result` | show the plan, or "no valid plan" with reasons |
| `POST /rerun` | run the GA again with a new seed ("another option") |
| `GET /dashboard` | eatery table plus latest benchmark results |
| `POST /api/recommend` | JSON in, JSON out, same engine |

Engine functions: `load_eateries`, `hard_filter`, `fitness`, `run_ga`, `brute_force`, `random_search`, `hill_climb`.

## 8. Frontend pages

- **Setup:** member cards (add/remove, 2 to 10), break minutes, optional yesterday's meal.
- **Result:** plan card, per-person order and cost, times, allergy warning, "why other eateries were excluded," "try another" button.
- **Dashboard:** eatery table, benchmark table and charts.

## 9. State management

No client framework. The Flask session holds the submitted group (small). The engine is stateless and takes a seed so results are reproducible. A little plain JavaScript handles adding and removing member cards.

## 10. Validation and security basics

- Budget is an integer in a sane range; break minutes 10 to 180; names <= 30 characters; allergies only from the fixed list; 2 to 10 members.
- Jinja autoescape stays on. CSRF protection on forms. `SECRET_KEY` comes from an environment variable, never from the repo. Debug mode only in development.
- Store no personal data beyond the session; do not log member names.
- **Safety wording:** the app never says "allergy-safe." Always show "Confirm ingredients with the vendor." Label halal as "observed signage," not certification.

## 11. Setup (Windows **(assumed)**)

```
mkdir ahata && cd ahata
git init
python -m venv .venv
.venv\Scripts\activate
pip install flask flask-wtf pytest
flask --app app run --debug
pytest
```

## 12. Build order (do not skip ahead)

| # | Step | Done when |
|---|---|---|
| 1 (done) | Contract: paper sketch of 3 screens, list of inputs and outputs (about 1 hour) | Both lists are written down |
| 2 | Data schema and 5 sample eateries | Files load without errors |
| 3 | Hard filter, run in a terminal | A test group returns valid dishes per person or "no valid plan" |
| 4 | Fitness function | 3 plans scored by hand match the code |
| 5 | Brute force | Returns the best plan on the 5 eateries |
| 6 | GA | Matches brute force on small cases most of the time |
| 6b | Shareable platters in the filter, fitness, brute force, and GA | The checks from steps 3 to 6 still pass with platters on |
| 7 | Baselines, benchmark runner, full data collection | Results CSV exists; about 15 to 20 real eateries loaded |
| 8 | Flask screens, then polished wireframes and styling | Full flow works in the browser |
| 9 | Evaluation and write-up | All success criteria in section 1 checked |

**First code to build (next):** `models.py`, `data_loader.py`, `hard_filter.py`, `fitness.py`, `brute_force`, and a terminal demo. That covers steps 2 to 5.

## 13. Evaluation plan

- Quality gap: GA fitness vs brute-force best.
- Runtime and how it grows with eateries, dishes, and group size. This shows where the GA starts to win. The honest result may be "not at campus size."
- Success rate over 30 seeded runs per method.
- Average vs worst-off scoring: check early that they actually give different plans.
- Crossover vs mutation-only GA; with vs without the yesterday's-meal term.
- Platters off vs on: with platters off, the exact best-dish-per-person shortcut should match the GA; with platters on, it should no longer work.
- Constraint check: 0 hard-rule violations across N random groups.
- User test: 5 to 10 students, would the group accept the recommendation?

## 14. Risks

| Risk | Mitigation |
|---|---|
| Data collection takes the most time | Start now; 5 eateries first, then grow |
| Allergen data is incomplete or wrong | `unknown` counts as unsafe; warnings on every result |
| GA randomness | Fixed seeds, report averages over many runs |
| Weak fitness weights | Write each weight down with a reason |
| GA never beats brute force at daily size | Report it as a finding; show the scale test |

## 15. Open items

- Deadline, and whether the project is individual or group.
- Does the course require a real database? (If yes, switch to SQLite; the schema above maps directly.)
- Does the course require a live demo or hosting?
- Which 15 to 20 eateries, and who collects the data?
