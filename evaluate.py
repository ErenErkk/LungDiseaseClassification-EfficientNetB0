"""Değerlendirme: python evaluate.py [--data veri_seti] [--out outputs]
Eğitilmiş modeli yükleyip test (yoksa val) setinde metrikleri hesaplar, grafikleri outputs/ içine kaydeder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ekransız ortamda (Colab, sunucu) da çalışsın; grafikler dosyaya kaydedilir
import matplotlib.pyplot as plt
import numpy as np

import common


def plot_history(hist: dict, out_dir: Path, boundary: int | None = None) -> None:
    """boundary: 1. aşamanın kaç epoch sürdüğü (grafikte dikey çizgiyle gösterilir)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, title in zip(axes, ("accuracy", "loss"), ("Doğruluk", "Kayıp")):
        ax.plot(hist[key], label="Eğitim")
        ax.plot(hist[f"val_{key}"], label="Doğrulama")
        if boundary:
            ax.axvline(boundary - 0.5, color="gray", linestyle="--", label="ince ayar başlangıcı")
        ax.set(title=title, xlabel="Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=120)
    plt.close(fig)


def run(model, class_names: list[str], gen, out_dir: Path, max_wrong_per_pair: int = 5) -> dict:
    import seaborn as sns
    from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                                 matthews_corrcoef, precision_score, recall_score)
    from tensorflow.keras.preprocessing.image import load_img

    out_dir.mkdir(parents=True, exist_ok=True)
    y_true = gen.classes
    y_pred = np.argmax(model.predict(gen, verbose=1), axis=1)
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }
    print("\n--- Metrikler ---")
    for k, v in metrics.items():
        print(f"{k:10s}: {v:.4f}")
    report = classification_report(y_true, y_pred, labels=list(range(len(class_names))),
                                   target_names=class_names, zero_division=0)
    print("\n--- Sınıf raporu ---\n" + report)
    (out_dir / "metrics.json").write_text(
        json.dumps({k: float(v) for k, v in metrics.items()}, indent=2), encoding="utf-8")
    (out_dir / "report.txt").write_text(
        "\n".join(f"{k}: {v:.4f}" for k, v in metrics.items()) + "\n\n" + report, encoding="utf-8"
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros(cm.shape, dtype=float), where=row_sums > 0)
    for data, fmt, name, title in ((cm, "d", "confusion_matrix.png", "Karışıklık matrisi (adet)"),
                                   (cm_norm, ".2f", "confusion_matrix_normalized.png",
                                    "Karışıklık matrisi (satır oranı = sınıf başına duyarlılık)")):
        fig = plt.figure(figsize=(8, 6))
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues", xticklabels=class_names, yticklabels=class_names)
        plt.title(title); plt.xlabel("Tahmin"); plt.ylabel("Gerçek")
        fig.tight_layout(); fig.savefig(out_dir / name, dpi=120); plt.close(fig)

    for t, tn in enumerate(class_names):
        for p, pn in enumerate(class_names):
            wrong = [i for i in range(len(y_true)) if y_true[i] == t and y_pred[i] == p and t != p]
            if not wrong:
                continue
            fig = plt.figure(figsize=(15, 4))
            for j, idx in enumerate(wrong[:max_wrong_per_pair]):
                plt.subplot(1, max_wrong_per_pair, j + 1)
                plt.imshow(load_img(gen.filepaths[idx], target_size=common.IMG_SIZE)); plt.axis("off")
                plt.title(f"{tn} → {pn}")
            fig.suptitle(f"Yanlış: gerçek {tn}, tahmin {pn} ({len(wrong)} adet)")
            fig.savefig(out_dir / f"wrong_{tn}_as_{pn}.png".replace(" ", "_"), dpi=100); plt.close(fig)
    print(f"Grafikler ve rapor: {out_dir}/")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Eğitilmiş modeli değerlendir")
    ap.add_argument("--data", type=Path, default=common.DATA_DIR)
    ap.add_argument("--out", type=Path, default=common.OUT_DIR)
    args = ap.parse_args()
    common.check_dataset(args.data)
    common.setup_gpu()
    model, cfg = common.load_trained(args.out)
    gen = common.eval_generator(common.eval_dir(args.data))
    if sorted(gen.class_indices) != sorted(cfg.class_names):
        raise SystemExit("Veri setindeki sınıflar modelin eğitildiği sınıflarla uyuşmuyor.")
    run(model, cfg.class_names, gen, args.out)


if __name__ == "__main__":
    main()
