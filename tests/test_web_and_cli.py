from pathlib import Path

from nnplayground.cli import main

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "web" / "index.html").read_text(encoding="utf-8")


def test_web_app_has_all_controls():
    for element_id in ("board", "loss", "dataset", "layers", "neurons", "lr",
                       "activation", "brush", "play", "step", "reset", "regen",
                       "theme"):
        assert f'id="{element_id}"' in HTML


def test_web_app_offers_every_dataset_and_activation():
    for value in ("xor", "circles", "moons", "spiral", "blobs",
                  "tanh", "relu", "sigmoid"):
        assert f'value="{value}"' in HTML


def test_web_app_is_fully_offline():
    assert "http://" not in HTML
    assert "https://" not in HTML
    assert "<script src" not in HTML
    assert "<link" not in HTML


def test_cli_train_runs(capsys):
    assert main(["train", "--dataset", "blobs", "--epochs", "30"]) == 0
    out = capsys.readouterr().out
    assert "dataset=blobs" in out
    assert "accuracy" in out
