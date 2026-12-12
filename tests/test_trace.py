import pytest

from engine.data_loader import SAMPLE_PATH, load_eateries
from engine.trace import main, scenarios, trace


def run_trace(name, capsys, seed=0):
    group, platters, only_e5 = scenarios()[name]
    eateries = load_eateries(SAMPLE_PATH)
    if only_e5:
        eateries = [e for e in eateries if e.id == "e5"]
    result = trace(group, eateries, platters, seed)
    return result, capsys.readouterr().out


@pytest.mark.parametrize("name", ["default", "sharing"])
def test_every_stage_is_printed_and_the_result_checks_out(name, capsys):
    result, text = run_trace(name, capsys)
    for stage in ("STAGE 0", "STAGE 1", "STAGE 2", "STAGE 3", "STAGE 4", "STAGE 5", "STAGE 6"):
        assert stage in text
    assert result.found
    assert "same score" in text and "0 violations" in text


def test_same_seed_same_text(capsys):
    assert run_trace("sharing", capsys, seed=2)[1] == run_trace("sharing", capsys, seed=2)[1]


def test_the_sharing_scenario_shows_a_repair(capsys):
    _, text = run_trace("sharing", capsys)
    assert "problem:" in text and "after repair" in text


def test_the_score_table_adds_up(capsys):
    result, text = run_trace("default", capsys)
    assert f"{result.score.total:.4f}" in text


def test_cli_runs(capsys):
    assert main(["--scenario", "sharing", "--seed", "1"]) == 0
    assert "STAGE 6" in capsys.readouterr().out
