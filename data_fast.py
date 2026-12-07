"""Hızlı veri hattı: görüntüleri bir kez RAM'e (uint8) okur, artırmayı GPU'da yapar.

ImageDataGenerator CPU'da her epoch'ta diskten yeniden okuyup artırdığı için Colab'ın 2 çekirdekli
CPU'sunda GPU'yu bekletir. Burada decode bir kez yapılır (npz önbelleği ile), epoch'lar çok hızlanır.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

import common

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _load_uint8(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB").resize((common.IMG_SIZE[1], common.IMG_SIZE[0]), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def load_dir_arrays(split_dir: Path, class_names: list[str] | None = None, workers: int = 4):
    """split_dir/<sınıf>/*.png → (X uint8 [N,H,W,3], y int [N], class_names, yollar). Sınıflar alfabetik."""
    split_dir = Path(split_dir)
    names = class_names or sorted(p.name for p in split_dir.iterdir() if p.is_dir())
    paths, labels = [], []
    for idx, cls in enumerate(names):
        files = sorted(f for f in (split_dir / cls).iterdir() if f.suffix.lower() in EXTS)
        paths += files
        labels += [idx] * len(files)
    with ThreadPoolExecutor(workers) as ex:
        X = np.stack(list(ex.map(_load_uint8, paths))) if paths else np.zeros((0, *common.IMG_SIZE, 3), np.uint8)
    return X, np.asarray(labels, dtype=np.int64), names, [str(p) for p in paths]


def load_cached(split_dir: Path, cache_dir: Path, class_names: list[str] | None = None):
    """load_dir_arrays + .npz önbelleği (aynı oturumda yeniden başlatınca saniyeler sürer)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"{Path(split_dir).name}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        return z["X"], z["y"], list(z["names"])
    X, y, names, _ = load_dir_arrays(split_dir, class_names)
    np.savez(f, X=X, y=y, names=np.array(names))
    return X, y, names


def make_datasets(X_tr, y_tr, X_va, y_va, n_classes: int, batch: int = 32, seed: int = 42):
    """(train_ds, val_ds): float32 0–255 görüntü, one-hot etiket. Artırma GPU'da, yalnızca train'de."""
    import tensorflow as tf
    from tensorflow import keras

    aug = keras.Sequential([
        keras.layers.RandomFlip("horizontal", seed=seed),
        keras.layers.RandomRotation(0.04, fill_mode="nearest", seed=seed),
        keras.layers.RandomTranslation(0.1, 0.1, fill_mode="nearest", seed=seed),
        keras.layers.RandomZoom(0.1, fill_mode="nearest", seed=seed),
        keras.layers.RandomBrightness(0.15, value_range=(0, 255), seed=seed),
        keras.layers.RandomContrast(0.15, seed=seed),
    ])
    auto = tf.data.AUTOTUNE
    onehot = lambda y: tf.one_hot(y, n_classes)
    train = (tf.data.Dataset.from_tensor_slices((X_tr, y_tr))
             .shuffle(len(X_tr), seed=seed, reshuffle_each_iteration=True)
             .batch(batch)
             .map(lambda x, y: (tf.clip_by_value(aug(tf.cast(x, tf.float32), training=True), 0.0, 255.0), onehot(y)),
                  num_parallel_calls=auto)
             .prefetch(auto))
    val = (tf.data.Dataset.from_tensor_slices((X_va, y_va)).batch(batch)
           .map(lambda x, y: (tf.cast(x, tf.float32), onehot(y)), num_parallel_calls=auto)
           .prefetch(auto))
    return train, val
