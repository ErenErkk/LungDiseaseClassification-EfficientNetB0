import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402
import split_test  # noqa: E402

CLASSES = ["bacterial", "corona virus", "normal", "tuberculosis", "viral"]


def test_meta_roundtrip(tmp_path):
    cfg = common.ModelConfig(class_names=CLASSES, units=512, l2=0.02)
    common.save_meta(cfg, tmp_path)
    assert common.load_meta(tmp_path) == cfg


def test_load_meta_missing_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        common.load_meta(tmp_path)


def test_load_image_shape_range_and_grayscale(tmp_path):
    p = tmp_path / "gray.png"
    Image.fromarray(np.full((300, 100), 200, dtype="uint8")).save(p)  # tek kanallı, dikdörtgen
    a = common.load_image(p)
    assert a.shape == (224, 224, 3) and a.dtype == np.float32
    assert a.max() == 200 and a.min() == 200  # 0-255 ölçeği korunur, 255'e bölünmez


def test_load_image_rgba_and_jpeg(tmp_path):
    Image.new("RGBA", (50, 60), (10, 20, 30, 128)).save(tmp_path / "a.png")
    Image.new("RGB", (50, 60), (10, 20, 30)).save(tmp_path / "b.jpg")
    assert common.load_image(tmp_path / "a.png").shape == (224, 224, 3)
    assert common.load_image(tmp_path / "b.jpg").shape == (224, 224, 3)


class FakeModel:
    def __init__(self, probs):
        self.probs = np.array([probs], dtype="float32")
        self.seen = None

    def predict(self, x, verbose=0):
        self.seen = x
        return self.probs


def test_predict_path_ranks_and_batches(tmp_path):
    Image.new("RGB", (30, 30)).save(tmp_path / "x.png")
    m = FakeModel([0.1, 0.05, 0.6, 0.2, 0.05])
    label, conf, ranked = common.predict_path(m, CLASSES, tmp_path / "x.png")
    assert label == "normal" and conf == pytest.approx(60, abs=0.01)
    assert [n for n, _ in ranked] == ["normal", "tuberculosis", "bacterial"]
    assert m.seen.shape == (1, 224, 224, 3)


def test_class_weights_balanced():
    w = common.class_weight_dict([0] * 8 + [1] * 2)
    assert w[1] == pytest.approx(w[0] * 4)  # az örnekli sınıfa 4 kat ağırlık


def test_eval_dir_prefers_test(tmp_path):
    (tmp_path / "val").mkdir()
    assert common.eval_dir(tmp_path) == tmp_path / "val"
    (tmp_path / "test").mkdir()
    assert common.eval_dir(tmp_path) == tmp_path / "test"


def _make_val(tmp_path, per_class=10):
    for c in ("a", "b"):
        d = tmp_path / "val" / c
        d.mkdir(parents=True)
        for i in range(per_class):
            (d / f"{i}.png").write_bytes(b"x")
    (tmp_path / "val" / "a" / "notes.txt").write_text("resim değil")


def test_split_plan_is_stratified_deterministic_and_skips_non_images(tmp_path):
    _make_val(tmp_path)
    m1 = split_test.plan_split(tmp_path / "val", tmp_path / "test", 0.5)
    m2 = split_test.plan_split(tmp_path / "val", tmp_path / "test", 0.5)
    assert m1 == m2
    assert sum(1 for s, _ in m1 if s.parent.name == "a") == 5
    assert sum(1 for s, _ in m1 if s.parent.name == "b") == 5
    assert all(s.suffix == ".png" for s, _ in m1)
    assert all(s.exists() for s, _ in m1)  # plan hiçbir şeyi taşımaz


def test_split_rejects_bad_fraction(tmp_path):
    _make_val(tmp_path)
    with pytest.raises(ValueError):
        split_test.plan_split(tmp_path / "val", tmp_path / "test", 1.0)


# ---- check_dataset ----
def _mk(tmp, split, cls, n):
    d = tmp / split / cls
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (d / f"{i}.png").write_bytes(b"x")


def test_check_dataset_ok_and_counts(tmp_path):
    for s in ("train", "val"):
        for c in ("a", "b"):
            _mk(tmp_path, s, c, 3)
    counts = common.check_dataset(tmp_path)
    assert counts["train"] == {"a": 3, "b": 3} and "test" not in counts


def test_check_dataset_missing_val_names_what_exists(tmp_path):
    _mk(tmp_path, "train", "a", 3)
    with pytest.raises(FileNotFoundError, match="val"):
        common.check_dataset(tmp_path)


def test_check_dataset_class_mismatch_and_empty_class(tmp_path):
    _mk(tmp_path, "train", "a", 3); _mk(tmp_path, "val", "b", 3)
    with pytest.raises(ValueError, match="farklı"):
        common.check_dataset(tmp_path)
    _mk(tmp_path, "val", "a", 0)
    (tmp_path / "val" / "b").rename(tmp_path / "val" / "b2")
    _mk(tmp_path, "train", "b2", 3)
    with pytest.raises(ValueError, match="az olan"):
        common.check_dataset(tmp_path)
