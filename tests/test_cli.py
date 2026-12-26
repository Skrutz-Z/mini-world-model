from world_model.cli import main


def test_show_prints_grid(capsys):
    assert main(["show"]) == 0
    assert "G" in capsys.readouterr().out


def test_evaluate_prints_metrics(capsys):
    assert main(["evaluate", "--train-steps", "1500", "--episodes", "10"]) == 0
    out = capsys.readouterr().out
    assert "next-state accuracy" in out
    assert "random success" in out


def test_explain_at_a_cell(capsys):
    assert main(["explain", "--state", "0,0", "--train-steps", "1500"]) == 0
    assert "chooses" in capsys.readouterr().out


def test_explain_rejects_wall_and_bad_format(capsys):
    assert main(["explain", "--state", "2,1"]) == 3
    assert main(["explain", "--state", "nope"]) == 3
