"""Grad-CAM: modelin karar verirken görüntünün neresine baktığını gösteren ısı haritası.

  python gradcam.py resim.jpg ...                 # verilen resimler için
  python gradcam.py --data veri_seti --per-class 4  # her sınıftan örnek resimler için
Çıktılar outputs/gradcam/ klasörüne kaydedilir. Isı haritası bir açıklama aracıdır, kanıt değildir:
model akciğer yerine yazıya/işarete bakıyorsa burada görürsün.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image

import common


def compute_cam(model, image: np.ndarray, class_idx: int | None = None):
    """(cam 0-1 arası, sınıf indeksi, olasılıklar) döndürür. image: common.load_image çıktısı."""
    import tensorflow as tf

    base = next(l for l in model.layers if isinstance(l, tf.keras.Model))
    head = model.layers[model.layers.index(base) + 1:]
    x = tf.convert_to_tensor(image[None, ...])
    with tf.GradientTape() as tape:
        feats = base(x, training=False)
        tape.watch(feats)
        y = feats
        for layer in head:
            y = layer(y, training=False)
        if class_idx is None:
            class_idx = int(tf.argmax(y[0]))
        score = y[:, class_idx]
    grads = tape.gradient(score, feats)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * feats, axis=-1))[0].numpy()
    top = cam.max()
    return (cam / top if top > 0 else cam), class_idx, y[0].numpy()


def overlay_heatmap(image_u8: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Isı haritasını (0-1) görüntünün üstüne bindirir. image_u8: (H, W, 3) uint8."""
    import matplotlib

    h, w = image_u8.shape[:2]
    small = Image.fromarray(np.uint8(np.clip(cam, 0, 1) * 255))
    resized = np.asarray(small.resize((w, h), Image.Resampling.BICUBIC), dtype="float32") / 255.0
    colors = matplotlib.colormaps["jet"](resized)[..., :3] * 255.0
    out = (1 - alpha) * image_u8.astype("float32") + alpha * colors
    return np.clip(out, 0, 255).astype("uint8")


def explain(model, class_names: list[str], path: str | Path):
    """(orijinal uint8, ısı haritalı uint8, tahmin adı, güven %)"""
    img = common.load_image(path)
    cam, idx, probs = compute_cam(model, img)
    base = np.uint8(img)
    return base, overlay_heatmap(base, cam), class_names[idx], float(probs[idx]) * 100


def save_figure(model, class_names, path: Path, out_png: Path, true_name: str | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    orig, heat, pred, conf = explain(model, class_names, path)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(orig); axes[0].set_title("Orijinal" + (f" (gerçek: {true_name})" if true_name else ""))
    axes[1].imshow(heat); axes[1].set_title(f"Tahmin: {pred} (%{conf:.0f})")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(out_png, dpi=110); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Grad-CAM ısı haritaları")
    ap.add_argument("images", nargs="*", type=Path)
    ap.add_argument("--data", type=Path, default=None, help="veri seti klasörü (test varsa test, yoksa val kullanılır)")
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--out", type=Path, default=common.OUT_DIR)
    args = ap.parse_args()
    if not args.images and not args.data:
        ap.error("resim yolu ya da --data ver")

    model, cfg = common.load_trained(args.out)
    out = args.out / "gradcam"
    out.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[Path, str | None]] = [(p, None) for p in args.images]
    if args.data:
        rng = random.Random(0)
        for cls in sorted(p for p in common.eval_dir(args.data).iterdir() if p.is_dir()):
            files = sorted(f for f in cls.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
            jobs += [(f, cls.name) for f in rng.sample(files, min(args.per_class, len(files)))]
    for path, true_name in jobs:
        png = out / f"{true_name + '_' if true_name else ''}{path.stem}.png"
        save_figure(model, cfg.class_names, path, png, true_name)
    print(f"{len(jobs)} ısı haritası: {out}/")


if __name__ == "__main__":
    main()
