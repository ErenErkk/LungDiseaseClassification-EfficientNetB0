"""Komut satırından tahmin: python predict.py resim1.jpg resim2.png"""
import argparse
from pathlib import Path

import common


def main() -> None:
    ap = argparse.ArgumentParser(description="Göğüs görüntüsü sınıflandırma (eğitim amaçlı)")
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=common.OUT_DIR)
    args = ap.parse_args()
    model, cfg = common.load_trained(args.out)
    for path in args.images:
        label, conf, ranked = common.predict_path(model, cfg.class_names, path)
        print(f"{path}: {label} (%{conf:.1f})  |  " + ", ".join(f"{n} %{p:.1f}" for n, p in ranked))


if __name__ == "__main__":
    main()
