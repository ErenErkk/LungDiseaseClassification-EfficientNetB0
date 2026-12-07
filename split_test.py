"""val klasöründen ayrı bir test seti oluşturur (dosyaları TAŞIR).

Varsayılan olarak yalnızca ne yapacağını gösterir; gerçekten taşımak için --apply ver.
  python split_test.py            # önizleme
  python split_test.py --apply    # val'in %50'sini test'e taşır (her sınıftan)
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import common

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def plan_split(val_dir: Path, test_dir: Path, fraction: float = 0.5, seed: int = 42) -> list[tuple[Path, Path]]:
    """Her sınıf klasöründen fraction oranında dosyayı (kaynak, hedef) çiftleri olarak seçer."""
    if not 0 < fraction < 1:
        raise ValueError("fraction 0 ile 1 arasında olmalı")
    rng = random.Random(seed)
    moves = []
    for cls in sorted(p for p in val_dir.iterdir() if p.is_dir()):
        files = sorted(f for f in cls.iterdir() if f.suffix.lower() in IMAGE_EXT)
        rng.shuffle(files)
        for f in files[: round(len(files) * fraction)]:
            moves.append((f, test_dir / cls.name / f.name))
    return moves


def count_images(d: Path) -> int:
    return sum(1 for f in d.rglob("*") if f.suffix.lower() in IMAGE_EXT) if d.exists() else 0


def top_up_val(data: Path, min_val: int = 300, fraction: float = 0.12, seed: int = 42) -> int:
    """val çok küçükse (< min_val) train'den her sınıfın fraction oranını val'e TAŞIR. Taşınan sayıyı döndürür."""
    train, val = data / "train", data / "val"
    if count_images(val) >= min_val:
        return 0
    n = 0
    for src, dst in plan_split(train, val, fraction, seed):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=common.DATA_DIR)
    ap.add_argument("--fraction", type=float, default=0.5)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--min-val", type=int, default=300, help="val bundan küçükse train'den tamamlanır")
    args = ap.parse_args()
    val, test = args.data / "val", args.data / "test"
    if args.apply:
        moved = top_up_val(args.data, args.min_val)
        if moved:
            print(f"val çok küçüktü: train'den {moved} dosya val'e taşındı.")
    if test.exists():
        print(f"{test} zaten var, test ayrımı atlandı.")
        return
    moves = plan_split(val, test, args.fraction)
    print(f"{len(moves)} dosya val → test taşınacak.")
    if not args.apply:
        print("Önizleme: hiçbir şey taşınmadı. Uygulamak için --apply ekle.")
        return
    for src, dst in moves:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    print("Tamam. Artık değerlendirme test setinde yapılır.")


if __name__ == "__main__":
    main()
