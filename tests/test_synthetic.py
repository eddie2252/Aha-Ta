import random

from engine.baselines import brute_force
from engine.hard_filter import hard_filter
from engine.models import CATEGORIES
from engine.synthetic import random_eateries, scale_group
from engine.validate import plan_violations


def test_same_seed_same_data():
    a = random_eateries(random.Random(5), 4)
    b = random_eateries(random.Random(5), 4)
    c = random_eateries(random.Random(6), 4)
    assert a == b and a != c


def test_shape_and_ranges():
    eateries = random_eateries(random.Random(1), 8, dishes=7, platters=2)
    assert len(eateries) == 8 and len({e.id for e in eateries}) == 8
    for e in eateries:
        assert e.name.startswith("SYNTH") and len(e.dishes) == 7 and len(e.platters) == 2
        assert all(isinstance(d.price, int) and d.price >= 1 and d.category in CATEGORIES for d in e.dishes)
        assert all(3 <= p.serves <= 5 and p.category != "drink" for p in e.platters)
        assert len({i.id for i in (*e.dishes, *e.platters)}) == 9  # ids never clash


def test_scale_group_has_the_requested_size():
    rng = random.Random(2)
    ids = ["s1", "s2"]
    for size in (3, 6, 10):
        assert len(scale_group(rng, size, ids).members) == size


def test_generated_data_goes_through_the_whole_engine():
    rng = random.Random(3)
    eateries = random_eateries(rng, 6)
    for _ in range(20):
        group = scale_group(rng, 4, [e.id for e in eateries])
        result = brute_force(eateries, group, allow_platters=True)
        assert result.found == hard_filter(eateries, group, True).has_plan
        if result.found:
            assert plan_violations(result.plan, eateries, group) == []
