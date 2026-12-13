from flask import Blueprint, current_app, redirect, render_template, request, session, url_for

from engine.baselines import TooManyCombinations, brute_force
from engine.fitness import FitnessConfig
from engine.ga import GAConfig, run_ga
from engine.models import ALLERGENS, WANT_TYPES, Group, Member

bp = Blueprint("main", __name__)
APP_FITNESS = FitnessConfig(walking=0.30, amenities=0.20, affordability=0.30, variety=0.20, spend_target=0.85)
SLOTS = 10  # person rows on the form; blank names are ignored (no JavaScript needed)


def defaults():
    form = {"break_minutes": ["50"], "unknown_is_unsafe": ["on"]}
    form.update({f"want_{i}": ["meal"] for i in range(SLOTS)})
    return form


def parse(form, eateries):
    """form: dict of lists (request.form.to_dict(flat=False), or the copy kept in the session).
    Returns (Group, []) or (None, [messages]). The engine's own checks do the range validation."""
    one = lambda key: (form.get(key) or [""])[0].strip()
    errors, members = [], []
    for i in range(SLOTS):
        name = one(f"name_{i}")
        if not name:
            continue
        budget = one(f"budget_{i}")
        if not (budget.isascii() and budget.isdigit()):
            errors.append(f"{name}: budget must be a whole number of pesos")
            continue
        try:
            members.append(Member(name, int(budget), f"halal_{i}" in form,
                                  frozenset(form.get(f"allergy_{i}", [])), frozenset(form.get(f"want_{i}", []))))
        except ValueError as e:
            errors.append(f"{name}: {e}")
    minutes = one("break_minutes")
    yesterday = one("yesterday") or None
    if not (minutes.isascii() and minutes.isdigit()):
        errors.append("break length must be a whole number of minutes")
    if yesterday not in {None, *(e.id for e in eateries)}:
        errors.append("unknown eatery for yesterday")
    if errors:
        return None, errors
    try:
        return Group(tuple(members), int(minutes), "needs_outlets" in form,
                     unknown_is_unsafe="unknown_is_unsafe" in form, yesterday_eatery_id=yesterday), []
    except ValueError as e:
        return None, [str(e)]


@bp.get("/")
def index():
    return redirect(url_for("main.setup"))


@bp.route("/setup", methods=["GET", "POST"])
def setup():
    eateries = current_app.config["EATERIES"]
    errors, status = [], 200
    form = session.get("form") or defaults()
    if request.method == "POST":
        form = request.form.to_dict(flat=False)
        form.pop("csrf_token", None)
        group, errors = parse(form, eateries)
        if group:
            session.update(form=form, excluded=[], seed=0)
            return redirect(url_for("main.result"))
        status = 400
    return render_template("setup.html", f=form, errors=errors, eateries=eateries, slots=SLOTS,
                           allergens=ALLERGENS, wants=WANT_TYPES), status


@bp.get("/result")
def result():
    eateries = current_app.config["EATERIES"]
    group, _ = parse(session.get("form") or {}, eateries)
    if group is None:
        return redirect(url_for("main.setup"))
    excluded = session.get("excluded", [])
    pool = [e for e in eateries if e.id not in excluded]
    found = run_ga(pool, group, APP_FITNESS, GAConfig(seed=session.get("seed", 0)), allow_platters=True)
    if found.failed:  # shortcut: rare GA miss (repair is a heuristic); fall back to the exact search if it is small enough
        try:
            found = brute_force(pool, group, APP_FITNESS, allow_platters=True)
        except TooManyCombinations:
            pass
    ctx = dict(group=group, found=found, skipped=[e.name for e in eateries if e.id in excluded],
               left_out=[(c.eatery.name, c.primary_reason.text) for c in found.filter.checks if not c.valid])
    if found.found:
        eatery = next(e for e in pool if e.id == found.plan.eatery_id)
        items = {i.id: i for i in (*eatery.dishes, *eatery.platters)}
        budgets = {m.name: m.budget for m in group.members}
        check = next(c for c in found.filter.checks if c.eatery.id == eatery.id)
        warnings = ["Confirm ingredients with the vendor.", "Halal is based on the Foodpanda listing, not certification.",
                    f"Data for {eatery.name} was last checked on {eatery.last_verified:%d %b %Y}."]
        if check.unknown_dropped:
            warnings.append("Some dishes were left out because their allergen information is unknown.")
        ctx.update(eatery=eatery, warnings=warnings, rows=[
            (p.member, items[p.item_id].name, p.paid, budgets[p.member] - p.paid,
             [q.member for q in found.plan.picks if q.kind == "platter" and q.item_id == p.item_id and q.member != p.member])
            for p in found.plan.picks])
    return render_template("result.html", **ctx)


@bp.post("/rerun")
def rerun():
    if request.form.get("eatery_id") in {e.id for e in current_app.config["EATERIES"]}:
        session["excluded"] = [*session.get("excluded", []), request.form["eatery_id"]]
        session["seed"] = session.get("seed", 0) + 1
    return redirect(url_for("main.result"))


@bp.post("/reset")
def reset():
    session.update(excluded=[], seed=0)
    return redirect(url_for("main.result"))
