import pytest

from app import create_app
from engine.data_loader import SAMPLE_PATH


@pytest.fixture(autouse=True)
def sample_data(monkeypatch):
    monkeypatch.setenv("AHATA_DATA", str(SAMPLE_PATH))


@pytest.fixture
def client():
    app = create_app({"TESTING": True, "WTF_CSRF_ENABLED": False, "SECRET_KEY": "test"})
    return app.test_client()


def form(**over):
    data = {
        "break_minutes": "50", "unknown_is_unsafe": "on",
        "name_0": "Ejong", "budget_0": "75", "want_0": "meal",
        "name_1": "Peer 1", "budget_1": "60", "halal_1": "on", "want_1": "meal",
        "name_2": "Peer 2", "budget_2": "55", "allergy_2": "shellfish", "want_2": "meal",
    }
    data.update(over)
    return data


def test_setup_page_and_sample_banner(client):
    assert client.get("/").headers["Location"].endswith("/setup")
    page = client.get("/setup").get_data(as_text=True)
    assert "Find a place" in page and "SAMPLE DATA" in page


def test_a_good_group_gets_a_plan_with_the_warnings(client):
    assert client.post("/setup", data=form()).status_code == 302
    page = client.get("/result").get_data(as_text=True)
    assert "SAMPLE Eatery A" in page
    assert "Confirm ingredients with the vendor." in page and "Foodpanda listing" in page
    assert "allergy-safe" not in page.lower()


def test_bad_input_is_refused_and_keeps_what_was_typed(client):
    response = client.post("/setup", data=form(name_1="", budget_2="lots"))  # one person left, one bad budget
    page = response.get_data(as_text=True)
    assert response.status_code == 400
    assert "Peer 2: budget must be a whole number of pesos" in page
    assert 'value="Ejong"' in page


def test_one_person_is_not_a_group(client):
    page = client.post("/setup", data={"break_minutes": "50", "name_0": "A", "budget_0": "50"}).get_data(as_text=True)
    assert "a group needs 2 to 10 members" in page


def test_names_are_escaped(client):
    client.post("/setup", data=form(name_0="<script>alert(1)</script>"))
    page = client.get("/result").get_data(as_text=True)
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page


def test_no_valid_plan_says_why(client):
    client.post("/setup", data=form(budget_2="25"))
    page = client.get("/result").get_data(as_text=True)
    assert "No valid plan" in page and "Most limiting" in page and "no dish within P25" in page


def test_try_another_place_skips_it_and_can_be_undone(client):
    client.post("/setup", data=form())
    client.post("/rerun", data={"eatery_id": "e1"})  # e1 is the only workable place for this group
    page = client.get("/result").get_data(as_text=True)
    assert "No valid plan" in page and "You skipped SAMPLE Eatery A" in page
    client.post("/reset")
    assert "SAMPLE Eatery A" in client.get("/result").get_data(as_text=True)


def test_result_needs_a_group_and_rerun_ignores_junk(client):
    assert client.get("/result").headers["Location"].endswith("/setup")
    assert client.post("/rerun", data={"eatery_id": "nope"}).status_code == 302


def test_csrf_is_enforced():
    app = create_app({"TESTING": True, "SECRET_KEY": "test"})  # CSRF left on
    assert app.test_client().post("/setup", data=form()).status_code == 400
