# Ahata: Step 1 Contract (done)

Done when: the input list and the output list are written down and you agree with them.
Everything the engine needs must come from an input below or from the eatery data. Everything the screens show must come from an output below.

## 1. Inputs

### Per member (2 to 10 members)

| Field | Type | Required | Rule | Used by |
|---|---|---|---|---|
| name | text | yes | 1 to 30 characters | display only |
| budget | whole pesos | yes | 0 to 500, for this one meal | hard filter, fitness (money left) |
| halal_required | yes/no | yes | default no | hard filter |
| allergies | pick from fixed list | no | peanuts, shellfish, egg, fish, milk, gluten | hard filter |
| wants | pick any of meal, snack, dessert | no | none picked means a meal; pick all three for anything | hard filter |

### Per group

| Field | Type | Required | Rule | Used by |
|---|---|---|---|---|
| break_minutes | whole minutes | yes | 10 to 180, presets 30 / 45 / 60 / 90 | hard filter (time check) |
| needs_outlets | yes/no | no | default no | fitness (amenities) |
| needs_table | yes/no | no | default no | fitness (amenities) |
| yesterday_eatery | pick one eatery | no | from the eatery list, or none | fitness (variety term) |
| unknown_is_unsafe | yes/no | yes | default **yes** | hard filter (allergens) |

### Not typed by the user (comes from data or config)

- Walking, wait, and eating minutes, prices, halal signage, allergen tags: eatery data.
- Fairness mode (average vs worst-off) and fitness weights: config, set by us. Not on the setup screen.
- Start point: fixed at the main gate (a known limitation; every walk time is measured from there).

## 2. Outputs

### Result screen (a plan was found)

- Recommended eatery and its walk minutes.
- Total time vs break minutes, for example "31 of 50 minutes".
- For each member: dish or shared platter (and who shares it), what they pay, money left from their budget.
- Score breakdown: walking, amenities, affordability, variety.
- Warnings, always shown:
  - "Confirm ingredients with the vendor."
  - "Halal is based on observed signage, not certification."
  - Date the eatery data was last verified.
  - A note when any `unknown` allergen tag was treated as unsafe.
- "Try another place": runs again with the previous eatery excluded.
- Collapsed section: why each other eatery was excluded or ranked lower.

### Result screen (no valid plan)

- A clear "No valid plan" message.
- One reason per eatery, for example "Peer 2 has no dish within P55" or "52 minutes is more than the 50-minute break".
- The member or rule that excluded the most eateries, so the group knows what to relax.

### Dashboard

- Eatery table: name, walk minutes, halal signage observed, last verified, number of dishes.
- Benchmark table: method, mean fitness, gap vs brute force (%), runtime, success rate, number of runs.
- Scaling chart: runtime vs problem size for each method.

## 3. Screen sketches (rough, mobile width)

### Setup

```
+----------------------------------+
| Ahata - Aha ta mangaon?          |
+----------------------------------+
| Break length  [ 50 ] minutes     |
|   (30) (45) (60) (90)            |
|                                  |
| WHO'S EATING             [+ Add] |
| +------------------------------+ |
| | Name   [ Ejong          ]  x | |
| | Budget P [ 75 ]              | |
| | [ ] Halal only               | |
| | Allergies                    | |
| |  [ ] peanuts  [ ] shellfish  | |
| |  [ ] egg  [ ] fish  [ ] milk | |
| |  [ ] gluten                  | |
| +------------------------------+ |
| (more member cards...)           |
|                                  |
| GROUP NEEDS                      |
|  [ ] Outlets    [ ] Table        |
| We ate yesterday at [ none v ]   |
|                                  |
| Advanced                         |
|  [x] Treat unknown allergen info |
|      as unsafe                   |
|                                  |
| [        Find a place          ] |
+----------------------------------+
```

### Result: plan found

```
+----------------------------------+
| Go to: SAMPLE Eatery A           |
| 4 min walk - total 31 of 50 min  |
+----------------------------------+
| Ejong   SAMPLE rice meal    P55  |
|         P20 left                 |
| Peer 1  SAMPLE noodles      P60  |
|         P30 left                 |
| Peer 2  SAMPLE snack        P40  |
|         P15 left                 |
+----------------------------------+
| Why this place                   |
|  walking   ####.                 |
|  amenities ##...                 |
|  money     ###..                 |
|  fairness  ####.                 |
|  variety   #####                 |
+----------------------------------+
| ! Confirm ingredients with the   |
|   vendor. Halal = observed       |
|   signage. Data checked Dec 1.   |
+----------------------------------+
| [ Try another place ] [Edit group]|
| > Why other places were excluded |
+----------------------------------+
```

### Result: no valid plan

```
+----------------------------------+
| No valid plan                    |
|  SAMPLE Eatery A:                |
|    Peer 2 has no dish within P55 |
|  SAMPLE Eatery B:                |
|    52 min is more than 50 min    |
| Most limiting: Peer 2's budget   |
| [ Edit group ]                   |
+----------------------------------+
```

### Dashboard (staff/dev view)

```
+----------------------------------+
| Eateries (n)                     |
|  name | walk | halal | verified  |
+----------------------------------+
| Benchmark                        |
|  method | fitness | gap | time   |
|  success rate | runs             |
|  [ scaling chart ]               |
+----------------------------------+
```

## 4. Decisions (confirmed)

1. **Budget** is per person, for this one meal.
2. **Yesterday is one group-level field**: the eatery the group ate at. There is no per-member category. The variety term is a penalty for repeating yesterday's eatery.
3. **"Try another place"** excludes the previous eatery (each click adds one more to the excluded list) and re-runs.
4. **Group size** is 2 to 10.
5. **Unknown allergen info counts as unsafe** by default, with a visible toggle. This is my recommendation; confirm it.
6. **Single start point:** every walk time is measured from the main gate.
7. **Shareable platters (option B)** are the coupling feature. Each member orders an individual dish or joins one platter; sharers split the price; every sharer must be able to eat it. The full rules are in `plan.md`. Built after the base path works.

## 5. Known limits

- Walk times are from the main gate only, so a group starting far from it will see wrong times.
- Halal and allergen data are observed, not certified.
- Naive brute force gets slow with large groups (5 dishes and 10 people is about 10 million combinations per eatery), so `brute_force` refuses to run when the total number of combinations passes a cap (default 200,000, about 1.5 seconds); the scaling test raises the cap on purpose. A group of 6 with 5 dishes each is only 15,625 combinations, so the number of dishes matters as much as the group size.
