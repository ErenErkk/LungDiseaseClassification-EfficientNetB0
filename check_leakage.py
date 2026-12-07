"""Veri sızıntısı denetimi: aynı (ya da neredeyse aynı) görüntü hem train'de hem val/test'te mi?

  python check_leakage.py                 # rapor üretir (outputs/leakage_report.csv)
  python check_leakage.py --quarantine    # val/test'teki şüpheli dosyaları veri_seti/_sizinti_karantina/ altına TAŞIR
Birebir kopyalar kesindir. "Benzer" görüntüler (algısal özet) olasılıktır: göğüs röntgenleri birbirine
benzediği için gözle kontrol et. Aynı HASTAYA ait farklı görüntüleri bu araç yakalayamaz.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

import common

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def list_images(split_dir: Path) -> list[Path]:
    return sorted(f for f in split_dir.rglob("*") if f.is_file() and f.suffix.lower() in EXTS)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(path: Path, size: int = 8) -> int:
    """64 bitlik fark özeti: yeniden boyutlandırma ve yeniden sıkıştırmaya dayanıklıdır."""
    with Image.open(path) as im:
        im = im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def hamming_to_all(h: int, others: np.ndarray) -> np.ndarray:
    xor = others ^ np.uint64(h)
    return _POP8[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)


def find_leaks(train: list[Path], other: list[Path], threshold: int = 3):
    """other içindeki her dosya için train'deki (kesin, benzer) eşleşmeleri döndürür:
    [(other_dosya, train_dosya, 'kesin'|'benzer', mesafe)]"""
    if not train or not other:
        return []
    tr_md5 = {}
    for p in train:
        tr_md5.setdefault(md5(p), p)
    tr_hash = np.array([dhash(p) for p in train], dtype=np.uint64)
    found = []
    for p in other:
        m = md5(p)
        if m in tr_md5:
            found.append((p, tr_md5[m], "kesin", 0))
            continue
        d = hamming_to_all(dhash(p), tr_hash)
        j = int(d.argmin())
        if d[j] <= threshold:
            found.append((p, train[j], "benzer", int(d[j])))
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description="train ile val/test arasında sızıntı denetimi")
    ap.add_argument("--data", type=Path, default=common.DATA_DIR)
    ap.add_argument("--out", type=Path, default=common.OUT_DIR)
    ap.add_argument("--threshold", type=int, default=3, help="benzerlik eşiği (0-64 bit farkı, küçük = daha sıkı)")
    ap.add_argument("--quarantine", action="store_true", help="şüpheli val/test dosyalarını karantinaya taşı")
    args = ap.parse_args()

    train = list_images(args.data / "train")
    rows = []
    for split in ("val", "test"):
        d = args.data / split
        if not d.is_dir():
            continue
        leaks = find_leaks(train, list_images(d), args.threshold)
        n_exact = sum(1 for l in leaks if l[2] == "kesin")
        print(f"{split}: {len(list_images(d))} dosya, {n_exact} birebir kopya, {len(leaks) - n_exact} benzer")
        rows += [(split, str(a), str(b), kind, dist) for a, b, kind, dist in leaks]
    val, test = args.data / "val", args.data / "test"
    if val.is_dir() and test.is_dir():
        vt = find_leaks(list_images(val), list_images(test), args.threshold)
        print(f"test içinde val ile örtüşen: {len(vt)}")
        rows += [("test~val", str(a), str(b), kind, dist) for a, b, kind, dist in vt]

    args.out.mkdir(parents=True, exist_ok=True)
    report = args.out / "leakage_report.csv"
    with open(report, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bölüm", "dosya", "eşleşen_dosya", "tür", "mesafe"])
        w.writerows(rows)
    print(f"Rapor: {report} ({len(rows)} satır)")

    if args.quarantine:
        qdir = args.data / "_sizinti_karantina"
        moved = 0
        for label, src, _, _, _ in rows:
            split = "test" if label.startswith("test") else "val"  # "test~val" satırında taşınacak dosya test'tedir
            src = Path(src)
            if src.exists():
                dst = qdir / split / src.relative_to(args.data / split)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
                moved += 1
        print(f"{moved} dosya {qdir} altına taşındı (silinmedi).")
    elif rows:
        print("Taşımak için --quarantine ekle. Sızıntı varsa metrikler şişmiştir.")


if __name__ == "__main__":
    main()
