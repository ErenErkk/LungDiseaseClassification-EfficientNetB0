"""train/val/test'i yeniden böler: birbirine benzeyen görüntüler (dHash) hep AYNI parçada kalır.

Neden: bazı veri setlerinde aynı görüntünün kopyaları/artırılmış hâlleri hem train'de hem test'te
bulunur; bu doğruluğu şişirir. Burada benzer görüntüler gruplanır ve gruplar bütün olarak bölünür.
Dosyalar TAŞINIR (silinmez). Önizleme için --apply vermeyin.
  python regroup.py --data veri_seti --apply
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import numpy as np

import check_leakage as cl
import common

SPLITS = ("train", "val", "test")


def group_by_similarity(paths: list[Path], threshold: int = 3) -> list[list[Path]]:
    if not paths:
        return []
    hashes = np.array([cl.dhash(p) for p in paths], dtype=np.uint64)
    parent = list(range(len(paths)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(paths)):
        close = np.nonzero(cl.hamming_to_all(int(hashes[i]), hashes[i + 1:]) <= threshold)[0]
        for j in close + i + 1:
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[rj] = ri
    groups: dict[int, list[Path]] = {}
    for i, p in enumerate(paths):
        groups.setdefault(find(i), []).append(p)
    return list(groups.values())


def assign(groups: list[list[Path]], fractions=(0.7, 0.15, 0.15), seed: int = 42) -> dict[str, list[Path]]:
    """Grupları bölmelere, toplam dosya sayısı oranlarına yaklaşacak şekilde dağıtır."""
    rng = random.Random(seed)
    groups = sorted(groups, key=lambda g: (-len(g), str(g[0])))
    # büyük gruplar önce; eşit boyutlular rastgele sırada
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    total = sum(len(g) for g in groups)
    target = {s: f * total for s, f in zip(SPLITS, fractions)}
    out: dict[str, list[Path]] = {s: [] for s in SPLITS}
    for g in groups:
        # hedeften en çok eksik olan bölmeye ver
        s = max(SPLITS, key=lambda k: target[k] - len(out[k]))
        out[s].extend(g)
    return out


def regroup(data: Path, fractions=(0.7, 0.15, 0.15), threshold: int = 3, seed: int = 42, apply: bool = False):
    marker = data / ".regrouped"
    if apply and marker.exists():
        print("Bu veri seti zaten yeniden bölünmüş (.regrouped), atlandı.")
        return {}
    classes = sorted({c.name for s in SPLITS if (data / s).exists() for c in (data / s).iterdir() if c.is_dir()})
    summary = {}
    for cls in classes:
        paths = [p for s in SPLITS for p in cl.list_images(data / s / cls)]
        groups = group_by_similarity(paths, threshold)
        parts = assign(groups, fractions, seed)
        summary[cls] = {s: len(v) for s, v in parts.items()} | {"gruplar": len(groups), "toplam": len(paths)}
        if not apply:
            continue
        for s, files in parts.items():
            for f in files:
                dst = data / s / cls / f.name
                if dst == f:
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    dst = dst.with_name(f"{f.parent.parent.name}_{f.name}")
                shutil.move(str(f), str(dst))
    if apply:
        marker.write_text("ok")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=common.DATA_DIR)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--threshold", type=int, default=3)
    args = ap.parse_args()
    for cls, d in regroup(args.data, threshold=args.threshold, apply=args.apply).items():
        print(cls, d)
    print("Taşındı." if args.apply else "Önizleme: --apply ile uygula.")


if __name__ == "__main__":
    main()
