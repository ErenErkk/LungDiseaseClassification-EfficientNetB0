"""train.py'nin akış mantığı (aşamalar, resume, eşik): TensorFlow yerine sahte nesnelerle denenir.
Gerçek model eğitimini DOĞRULAMAZ; yalnızca betiğin kendi mantığını yakalar."""
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402


def _dataset(root):
    for s in ("train", "val"):
        for c in ("a", "b"):
            d = root / s / c
            d.mkdir(parents=True)
            for i in range(3):
                (d / f"{i}.png").write_bytes(b"x")


class FakeGen:
    class_indices = {"a": 0, "b": 1}
    classes = np.array([0, 0, 0, 1])


class FakeModel:
    def __init__(self, histories):
        self.histories = list(histories)
        self.compiled_lrs, self.fit_kwargs, self.loaded = [], [], []

    def compile(self, optimizer, **kw):
        self.compiled_lrs.append(optimizer)

    def fit(self, *a, **kw):
        self.fit_kwargs.append(kw)
        return SimpleNamespace(history=self.histories.pop(0))

    def load_weights(self, p):
        self.loaded.append(p)

    def evaluate(self, *a, **kw):
        return [0.5, 0.8]


@pytest.fixture
def env(tmp_path, monkeypatch):
    tf = MagicMock()
    tf.keras.optimizers.Adam.side_effect = lambda learning_rate: learning_rate
    img = types.ModuleType("tensorflow.keras.preprocessing.image")
    img.ImageDataGenerator = lambda **kw: SimpleNamespace(flow_from_directory=lambda *a, **k: FakeGen())
    for name, mod in {"tensorflow": tf, "tensorflow.keras": tf.keras,
                      "tensorflow.keras.preprocessing": MagicMock(),
                      "tensorflow.keras.preprocessing.image": img}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    data = tmp_path / "veri"; _dataset(data)
    model = FakeModel([{"accuracy": [0.6, 0.7], "val_accuracy": [0.5, 0.75], "loss": [1, .9], "val_loss": [1, .8]},
                       {"accuracy": [0.8], "val_accuracy": [0.9], "loss": [.5], "val_loss": [.4]}])
    monkeypatch.setattr(common, "setup_gpu", lambda: None)
    monkeypatch.setattr(common, "seed_everything", lambda s=42: None)
    monkeypatch.setattr(common, "build_model", lambda cfg, weights="imagenet": model)
    monkeypatch.setattr(common, "set_finetune", lambda m, n: 7)
    monkeypatch.setattr(common, "eval_generator", lambda d, b=32: FakeGen())
    import data_fast
    monkeypatch.setattr(data_fast, "load_cached",
                        lambda d, cache, names=None: (np.zeros((4, 2, 2, 3), np.uint8), np.array([0, 0, 0, 1]), ["a", "b"]))
    monkeypatch.setattr(data_fast, "make_datasets", lambda *a, **k: ("train_ds", "val_ds"))
    ev = types.ModuleType("evaluate")
    ev.calls = []
    ev.plot_history = lambda hist, out, boundary=None: ev.calls.append(("plot", hist, boundary))
    ev.run = lambda m, names, gen, out: ev.calls.append(("run", names))
    monkeypatch.setitem(sys.modules, "evaluate", ev)
    sys.modules.pop("train", None)
    import train
    return train, model, ev, data, tmp_path / "out"


def test_two_phases_run_in_order_with_threshold_and_merged_history(env, monkeypatch):
    train, model, ev, data, out = env
    monkeypatch.setattr(sys, "argv", ["train.py", "--data", str(data), "--out", str(out)])
    train.main()
    assert model.compiled_lrs == [1e-3, 5e-5]  # her aşamada yeniden compile
    assert len(model.fit_kwargs) == 2
    assert model.loaded == [str(out / common.WEIGHTS_NAME)]  # sonda en iyi ağırlık yüklenir
    plot = ev.calls[0]
    assert plot[2] == 2 and plot[1]["val_accuracy"] == [0.5, 0.75, 0.9]
    assert ev.calls[1] == ("run", ["a", "b"])
    assert (out / common.META_NAME).exists()


def test_resume_skips_phase_one(env, monkeypatch):
    train, model, ev, data, out = env
    out.mkdir(parents=True)
    (out / common.WEIGHTS_NAME).write_bytes(b"w")
    model.histories = [model.histories[1]]
    monkeypatch.setattr(sys, "argv", ["train.py", "--data", str(data), "--out", str(out), "--resume"])
    train.main()
    assert model.compiled_lrs == [5e-5, 5e-5]  # evaluate için + ince ayar için
    assert len(model.fit_kwargs) == 1
    assert ev.calls[0][2] is None


def test_bad_dataset_fails_before_tensorflow_work(env, monkeypatch, tmp_path):
    train, model, ev, data, out = env
    import shutil
    shutil.rmtree(data / "val")
    monkeypatch.setattr(sys, "argv", ["train.py", "--data", str(data), "--out", str(out)])
    with pytest.raises(FileNotFoundError, match="val"):
        train.main()
    assert model.fit_kwargs == []


def test_slow_generator_flag_uses_image_data_generator(env, monkeypatch):
    train, model, ev, data, out = env
    monkeypatch.setattr(sys, "argv", ["train.py", "--data", str(data), "--out", str(out), "--slow-generator"])
    train.main()
    assert ev.calls[1] == ("run", ["a", "b"]) and len(model.fit_kwargs) == 2
