"""Colab yardımcıları: Drive'daki veri setini (zip ya da klasör) Colab'ın hızlı yerel diskine hazırlar."""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path


def find_dataset_root(base: Path, max_depth: int = 4) -> Path:
    """`train` ve `val` klasörlerini birlikte içeren klasörü bulur (zip içinde fazladan klasör olabilir)."""
    base = Path(base)
    candidates = [base] + [p for p in sorted(base.rglob("*")) if p.is_dir()
                           and len(p.relative_to(base).parts) <= max_depth]
    for d in candidates:
        if (d / "train").is_dir() and (d / "val").is_dir():
            return d
    found = sorted(p.name for p in base.iterdir()) if base.is_dir() else []
    raise FileNotFoundError(
        f"{base} içinde 'train' ve 'val' klasörlerini birlikte içeren bir klasör bulunamadı. "
        f"Üst düzeyde bulunanlar: {found}. Klasör adları küçük harfle train/val olmalı."
    )


def prepare_dataset(src: str | Path, dest: str | Path = "/content") -> Path:
    """src: .zip dosyası ya da klasör. dest/veri_seti altında hazırlar ve yolunu döndürür.
    Zaten hazırsa tekrar kopyalamaz."""
    src, dest = Path(src), Path(dest)
    target = dest / "veri_seti"
    if target.is_dir() and (target / "train").is_dir() and (target / "val").is_dir():
        print(f"{target} zaten hazır, kopyalanmadı.")
        return target
    if not src.exists():
        raise FileNotFoundError(f"{src} bulunamadı. Drive'a yüklediğin dosyanın yolunu kontrol et.")
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / "_veri_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    if src.is_file():
        if src.suffix.lower() != ".zip":
            raise ValueError("Dosya .zip olmalı (ya da klasör ver).")
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        root = find_dataset_root(tmp)
        shutil.move(str(root), str(target))
    else:
        root = find_dataset_root(src)
        shutil.copytree(root, target)
    shutil.rmtree(tmp, ignore_errors=True)
    return target
