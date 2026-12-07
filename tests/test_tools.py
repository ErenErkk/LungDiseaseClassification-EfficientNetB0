import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import check_leakage as cl  # noqa: E402
import colab_utils  # noqa: E402
import gradcam  # noqa: E402
import train  # noqa: E402


def photo(seed, size=(200, 200)):
    """Düz gürültüden daha gerçekçi: bulanık, düşük frekanslı, 0-255'e yayılmış doku."""
    rng = np.random.default_rng(seed)
    img = Image.fromarray(rng.integers(0, 256, (size[1], size[0]), dtype="uint8")).filter(ImageFilter.GaussianBlur(10))
    a = np.asarray(img, dtype="float32")
    a = (a - a.min()) / (a.max() - a.min()) * 255
    return Image.fromarray(a.astype("uint8"))


# ---- sızıntı denetimi ----
def test_exact_duplicate_detected_even_when_renamed(tmp_path):
    (tmp_path / "train").mkdir(); (tmp_path / "val").mkdir()
    photo(1).save(tmp_path / "train" / "a.png")
    (tmp_path / "val" / "kopya.png").write_bytes((tmp_path / "train" / "a.png").read_bytes())
    leaks = cl.find_leaks(cl.list_images(tmp_path / "train"), cl.list_images(tmp_path / "val"))
    assert [(l[2], l[3]) for l in leaks] == [("kesin", 0)]


def test_resized_and_recompressed_copy_is_near_duplicate(tmp_path):
    (tmp_path / "train").mkdir(); (tmp_path / "val").mkdir()
    img = photo(2)
    img.save(tmp_path / "train" / "a.png")
    img.resize((170, 170)).save(tmp_path / "val" / "b.jpg", quality=85)
    leaks = cl.find_leaks(cl.list_images(tmp_path / "train"), cl.list_images(tmp_path / "val"))
    assert len(leaks) == 1 and leaks[0][2] == "benzer"


def test_different_images_are_not_flagged(tmp_path):
    (tmp_path / "train").mkdir(); (tmp_path / "val").mkdir()
    for i in range(5):
        photo(10 + i).save(tmp_path / "train" / f"t{i}.png")
    photo(99).save(tmp_path / "val" / "v.png")
    assert cl.find_leaks(cl.list_images(tmp_path / "train"), cl.list_images(tmp_path / "val")) == []


def test_find_leaks_empty_sides():
    assert cl.find_leaks([], [Path("x.png")]) == []
    assert cl.find_leaks([Path("x.png")], []) == []


def test_hamming_popcount():
    others = np.array([0, 1, 0xFFFFFFFFFFFFFFFF], dtype=np.uint64)
    assert list(cl.hamming_to_all(0, others)) == [0, 1, 64]


# ---- Colab veri hazırlığı ----
def _dataset(root: Path):
    for s in ("train", "val"):
        (root / s / "normal").mkdir(parents=True)
        (root / s / "normal" / "1.png").write_bytes(b"x")


def test_prepare_from_zip_with_extra_top_folder(tmp_path):
    src = tmp_path / "src" / "veri_seti"
    _dataset(src)
    zpath = tmp_path / "v.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for f in src.rglob("*"):
            z.write(f, Path("indirilen") / f.relative_to(tmp_path / "src"))
        z.writestr("__MACOSX/junk.txt", "x")
    out = colab_utils.prepare_dataset(zpath, tmp_path / "dest")
    assert (out / "train" / "normal" / "1.png").exists() and out.name == "veri_seti"
    assert colab_utils.prepare_dataset(zpath, tmp_path / "dest") == out  # ikinci çağrı kopyalamaz


def test_prepare_from_folder_and_errors(tmp_path):
    _dataset(tmp_path / "klasor")
    out = colab_utils.prepare_dataset(tmp_path / "klasor", tmp_path / "d2")
    assert (out / "val" / "normal" / "1.png").exists()
    with pytest.raises(FileNotFoundError, match="bulunamadı"):
        colab_utils.prepare_dataset(tmp_path / "yok.zip", tmp_path / "d3")
    (tmp_path / "bos").mkdir()
    with pytest.raises(FileNotFoundError, match="train"):
        colab_utils.find_dataset_root(tmp_path / "bos")


# ---- Grad-CAM bindirme ----
def test_overlay_heatmap_shape_dtype_and_effect():
    img = np.full((120, 80, 3), 128, dtype="uint8")
    cam = np.zeros((7, 7)); cam[3, 3] = 1.0
    out = gradcam.overlay_heatmap(img, cam)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert not np.array_equal(out, img)
    assert np.array_equal(gradcam.overlay_heatmap(img, np.zeros((7, 7)), alpha=0.0), img)


# ---- eğitim yardımcısı ----
def test_merge_history_concatenates_phases():
    m = train.merge_history({"accuracy": [0.1, 0.2]}, {"accuracy": [0.3], "loss": [1.0]})
    assert m == {"accuracy": [0.1, 0.2, 0.3], "loss": [1.0]}


def test_top_up_val_moves_from_train_when_val_small(tmp_path):
    import split_test
    for cls in ("A", "B"):
        (tmp_path / "train" / cls).mkdir(parents=True)
        (tmp_path / "val" / cls).mkdir(parents=True)
        for i in range(50):
            (tmp_path / "train" / cls / f"{i}.png").write_bytes(b"x")
        (tmp_path / "val" / cls / "v.png").write_bytes(b"x")
    moved = split_test.top_up_val(tmp_path, min_val=10, fraction=0.2)
    assert moved == 20
    assert split_test.count_images(tmp_path / "val") == 22
    assert split_test.top_up_val(tmp_path, min_val=10) == 0


def test_regroup_keeps_similar_images_together(tmp_path):
    import numpy as np
    from PIL import Image
    import regroup
    rng = np.random.default_rng(0)
    base = []
    for k in range(12):
        a = rng.integers(0, 255, (64, 64)).astype("uint8")
        a = np.kron(a[::8, ::8], np.ones((8, 8), dtype="uint8"))  # blokluk -> kararlı hash
        base.append(a)
    # her görüntünün bir kopyası train'de, biri test'te (sızıntı)
    for i, a in enumerate(base):
        for split in ("train", "test"):
            d = tmp_path / split / "A"
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(a).save(d / f"{split}_{i}.png")
    regroup.regroup(tmp_path, apply=True)
    where = {}
    for split in ("train", "val", "test"):
        for f in (tmp_path / split / "A").glob("*.png") if (tmp_path / split / "A").exists() else []:
            where.setdefault(f.stem.split("_")[1], set()).add(split)
    assert where and all(len(s) == 1 for s in where.values())


def test_data_fast_loads_arrays_and_cache(tmp_path):
    import numpy as np
    from PIL import Image
    import data_fast
    for cls, n in (("B", 3), ("A", 2)):
        d = tmp_path / "train" / cls
        d.mkdir(parents=True)
        for i in range(n):
            Image.fromarray((np.random.rand(40, 50) * 255).astype("uint8")).save(d / f"{i}.png")
    X, y, names, paths = data_fast.load_dir_arrays(tmp_path / "train")
    assert names == ["A", "B"] and X.shape == (5, 224, 224, 3) and X.dtype == np.uint8
    assert list(y) == [0, 0, 1, 1, 1] and len(paths) == 5
    X2, y2, names2 = data_fast.load_cached(tmp_path / "train", tmp_path / "cache")
    X3, y3, names3 = data_fast.load_cached(tmp_path / "train", tmp_path / "cache")
    assert (X2 == X3).all() and names3 == ["A", "B"] and (y3 == y).all()
