"""Eğitim: python train.py [--data veri_seti] [--epochs 100] [--batch 16] [--out outputs]"""
from __future__ import annotations

import argparse
from pathlib import Path

import common


def main() -> None:
    ap = argparse.ArgumentParser(description="EfficientNetB0 ile akciğer hastalığı sınıflandırma eğitimi")
    ap.add_argument("--data", type=Path, default=common.DATA_DIR)
    ap.add_argument("--out", type=Path, default=common.OUT_DIR)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    common.setup_gpu()
    args.out.mkdir(parents=True, exist_ok=True)

    common_args = dict(target_size=common.IMG_SIZE, class_mode="categorical", interpolation="bilinear")
    train_gen = ImageDataGenerator(
        rotation_range=15, width_shift_range=0.1, height_shift_range=0.1, shear_range=0.1,
        zoom_range=0.1, horizontal_flip=True, brightness_range=[0.85, 1.15],
        channel_shift_range=0.3, fill_mode="nearest",
    ).flow_from_directory(str(args.data / "train"), batch_size=args.batch, shuffle=True, **common_args)
    val_gen = ImageDataGenerator().flow_from_directory(
        str(args.data / "val"), batch_size=32, shuffle=False, **common_args
    )
    if train_gen.class_indices != val_gen.class_indices:
        raise SystemExit("train ve val klasörlerindeki sınıf adları aynı olmalı.")

    class_names = [n for n, _ in sorted(train_gen.class_indices.items(), key=lambda kv: kv[1])]
    cfg = common.ModelConfig(class_names=class_names)
    common.save_meta(cfg, args.out)  # arayüz ve tahmin bu dosyadan modeli aynen kurar

    model = common.build_model(cfg)
    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=0.005, momentum=0.9, nesterov=True),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    weights_path = args.out / common.WEIGHTS_NAME
    history = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=val_gen,
        class_weight=common.class_weight_dict(train_gen.classes),
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                str(weights_path), monitor="val_accuracy", mode="max",
                save_best_only=True, save_weights_only=True, verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", mode="max", patience=15, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=3, min_lr=1e-6),
        ],
    )
    # EarlyStopping en iyi ağırlıkları geri yükler; ModelCheckpoint dosyası da en iyi epoch'tur.
    # Eğitim erken bitmediyse dosya zaten en iyi ağırlıkları içerir; son durumu ezmemek için tekrar kaydetmiyoruz.
    print(f"Ağırlıklar: {weights_path}\nModel yapısı: {args.out / common.META_NAME}")

    import evaluate

    evaluate.plot_history(history.history, args.out)
    evaluate.run(model, class_names, common.eval_generator(common.eval_dir(args.data)), args.out)


if __name__ == "__main__":
    main()
