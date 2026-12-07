"""Eğitim (iki aşamalı): python train.py [--data veri_seti] [--out outputs]

1. aşama: taban model dondurulur, yalnızca sınıflandırma başlığı eğitilir (yüksek öğrenme oranı).
2. aşama: tabanın son katmanları (BatchNorm hariç) açılır, düşük öğrenme oranıyla ince ayar yapılır.
Her aşamada en iyi doğrulama doğruluğu `outputs/lung_model.weights.h5` dosyasına kaydedilir.
Colab oturumu kopsa bile `--resume` ile en iyi ağırlıktan 2. aşamaya devam edilir.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import common


def merge_history(*histories: dict) -> dict:
    merged: dict[str, list] = {}
    for h in histories:
        for k, v in h.items():
            merged.setdefault(k, []).extend(v)
    return merged


def main() -> None:
    ap = argparse.ArgumentParser(description="EfficientNetB0 ile akciğer hastalığı sınıflandırma eğitimi")
    ap.add_argument("--data", type=Path, default=common.DATA_DIR)
    ap.add_argument("--out", type=Path, default=common.OUT_DIR)
    ap.add_argument("--epochs1", type=int, default=15, help="1. aşama en fazla epoch")
    ap.add_argument("--epochs2", type=int, default=60, help="2. aşama en fazla epoch")
    ap.add_argument("--lr1", type=float, default=1e-3)
    ap.add_argument("--lr2", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--unfrozen", type=int, default=20, help="ince ayarda açılacak taban katman sayısı")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--slow-generator", action="store_true", help="hızlı RAM hattı yerine eski ImageDataGenerator")
    ap.add_argument("--resume", action="store_true", help="kayıtlı en iyi ağırlıktan 2. aşamaya devam et")
    args = ap.parse_args()

    counts = common.check_dataset(args.data)
    print("Veri seti:", {s: sum(c.values()) for s, c in counts.items()}, "\nSınıf başına:", counts["train"])

    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    common.setup_gpu()
    common.seed_everything(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    fast = not args.slow_generator
    if fast:
        import data_fast
        print("Görüntüler RAM'e okunuyor (bir kez)...")
        X_tr, y_tr, class_names = data_fast.load_cached(args.data / "train", Path("/tmp/lung_cache"))
        X_va, y_va, names_va = data_fast.load_cached(args.data / "val", Path("/tmp/lung_cache"), class_names)
        if class_names != names_va:
            raise SystemExit("train ve val klasörlerindeki sınıf adları aynı olmalı.")
        print(f"train {X_tr.shape}, val {X_va.shape}")
        train_data, val_data = data_fast.make_datasets(X_tr, y_tr, X_va, y_va, len(class_names), args.batch, args.seed)
        train_labels = y_tr
    else:
        gen_args = dict(target_size=common.IMG_SIZE, class_mode="categorical", interpolation="bilinear")
        train_data = ImageDataGenerator(
            rotation_range=15, width_shift_range=0.1, height_shift_range=0.1, shear_range=0.1,
            zoom_range=0.1, horizontal_flip=True, brightness_range=[0.85, 1.15],
            channel_shift_range=0.3, fill_mode="nearest",
        ).flow_from_directory(str(args.data / "train"), batch_size=args.batch, shuffle=True, seed=args.seed, **gen_args)
        val_data = ImageDataGenerator().flow_from_directory(
            str(args.data / "val"), batch_size=args.batch, shuffle=False, **gen_args
        )
        if train_data.class_indices != val_data.class_indices:
            raise SystemExit("train ve val klasörlerindeki sınıf adları aynı olmalı.")
        class_names = [n for n, _ in sorted(train_data.class_indices.items(), key=lambda kv: kv[1])]
        train_labels = train_data.classes
    cfg = common.ModelConfig(class_names=class_names, unfrozen_layers=args.unfrozen)
    common.save_meta(cfg, args.out)  # arayüz ve tahmin bu dosyadan modeli aynen kurar

    model = common.build_model(cfg)
    weights_path = args.out / common.WEIGHTS_NAME
    class_weights = common.class_weight_dict(train_labels)

    def compile_(lr: float) -> None:
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                      loss="categorical_crossentropy", metrics=["accuracy"])

    def fit(epochs: int, patience: int, best_so_far: float | None):
        ckpt = tf.keras.callbacks.ModelCheckpoint(
            str(weights_path), monitor="val_accuracy", mode="max", save_best_only=True,
            save_weights_only=True, verbose=1,
            **({"initial_value_threshold": best_so_far} if best_so_far is not None else {}),
        )
        return model.fit(
            train_data, epochs=epochs, validation_data=val_data, class_weight=class_weights,
            callbacks=[
                ckpt,
                tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max",
                                                 patience=patience, restore_best_weights=True),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=3, min_lr=1e-7),
            ],
        )

    h1: dict = {}
    best = None
    if args.resume and weights_path.exists():
        print(f"--resume: {weights_path} yüklendi, 1. aşama atlanıyor.")
        model.load_weights(str(weights_path))
        compile_(args.lr2)  # evaluate için compile gerekir
        best = float(model.evaluate(val_data, verbose=0)[1])
        print(f"Yüklenen ağırlığın val doğruluğu: {best:.4f}")
    else:
        print("\n=== 1. aşama: yalnızca sınıflandırma başlığı ===")
        compile_(args.lr1)
        h1 = fit(args.epochs1, patience=5, best_so_far=None).history
        best = max(h1["val_accuracy"])

    print("\n=== 2. aşama: ince ayar ===")
    n = common.set_finetune(model, args.unfrozen)
    print(f"Eğitilebilir taban katman sayısı: {n}")
    compile_(args.lr2)  # trainable değişince yeniden compile şart
    h2 = fit(args.epochs2, patience=10, best_so_far=best).history

    # Dosya, iki aşamanın tamamındaki en iyi val doğruluğunu içerir; sonuçları ondan raporla.
    model.load_weights(str(weights_path))
    print(f"\nEn iyi ağırlıklar: {weights_path}\nModel yapısı: {args.out / common.META_NAME}")

    import evaluate

    hist = merge_history(h1, h2) if h1 else h2
    evaluate.plot_history(hist, args.out, boundary=len(h1.get("accuracy", [])) or None)
    evaluate.run(model, class_names, common.eval_generator(common.eval_dir(args.data)), args.out)


if __name__ == "__main__":
    main()
