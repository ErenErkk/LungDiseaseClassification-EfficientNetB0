"""Ortak ayarlar, model tanımı ve görüntü yükleme.

Eğitim, değerlendirme, komut satırı tahmini ve arayüz aynı model tanımını ve aynı
görüntü ön işlemesini buradan kullanır; böylece eğitimdeki ve tahmindeki model uyumsuz olamaz.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)
DATA_DIR = Path("veri_seti")
OUT_DIR = Path("outputs")
WEIGHTS_NAME = "lung_model.weights.h5"  # Keras 3, ".weights.h5" ile bitmeyi şart koşar
META_NAME = "lung_model_meta.json"


@dataclass
class ModelConfig:
    """Modelin yapısını tanımlar. Eğitimde meta dosyasına yazılır, tahminde buradan okunur."""

    class_names: list[str]
    units: int = 256
    l2: float = 0.005
    dropout1: float = 0.3
    dropout2: float = 0.2
    unfrozen_layers: int = 20


def save_meta(cfg: ModelConfig, out_dir: Path = OUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / META_NAME
    path.write_text(json.dumps(asdict(cfg), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_meta(out_dir: Path = OUT_DIR) -> ModelConfig:
    path = out_dir / META_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} yok. Önce `python train.py` ile modeli eğit.")
    data = json.loads(path.read_text(encoding="utf-8"))
    return ModelConfig(**data)


def setup_gpu() -> None:
    import tensorflow as tf

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:  # bellek ayarı model oluşturulduktan sonra değişmez
            print(e)


def build_model(cfg: ModelConfig, weights: str | None = "imagenet"):
    """EfficientNetB0 + sınıflandırma başlığı. Taban model dondurulmuş başlar (1. aşama);
    ince ayar için set_finetune() çağır. Eğitilmiş ağırlık yükleyeceksen weights=None ver
    (ImageNet ağırlığını gereksiz yere indirmez)."""
    import tensorflow as tf
    from tensorflow.keras import layers, models

    base = tf.keras.applications.EfficientNetB0(
        weights=weights, include_top=False, input_shape=(*IMG_SIZE, 3)
    )
    base.trainable = False

    reg = tf.keras.regularizers.l2(cfg.l2)
    return models.Sequential(
        [
            base,
            layers.GlobalAveragePooling2D(),
            layers.Dense(cfg.units, activation="relu", kernel_regularizer=reg),
            layers.BatchNormalization(),
            layers.Dropout(cfg.dropout1),
            layers.Dense(cfg.units, activation="relu", kernel_regularizer=reg),
            layers.BatchNormalization(),
            layers.Dropout(cfg.dropout2),
            layers.Dense(len(cfg.class_names), activation="softmax"),
        ]
    )


def set_finetune(model, unfrozen_layers: int) -> int:
    """2. aşama: taban modelin son `unfrozen_layers` katmanını eğitime açar.
    BatchNormalization katmanları donuk kalır (ince ayarda kararlılık için standart uygulama).
    Değişiklikten sonra modeli yeniden compile etmek gerekir. Eğitilebilir katman sayısını döndürür."""
    import tensorflow as tf

    base = next(l for l in model.layers if isinstance(l, tf.keras.Model))
    base.trainable = True
    cut = len(base.layers) - unfrozen_layers
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= cut and not isinstance(layer, tf.keras.layers.BatchNormalization)
    return sum(1 for l in base.layers if l.trainable)


def seed_everything(seed: int = 42) -> None:
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)


def load_trained(out_dir: Path = OUT_DIR):
    """Eğitilmiş modeli meta dosyasındaki yapıyla kurup ağırlıkları yükler."""
    cfg = load_meta(out_dir)
    weights = out_dir / WEIGHTS_NAME
    if not weights.exists():
        raise FileNotFoundError(f"{weights} yok. Önce `python train.py` ile modeli eğit.")
    model = build_model(cfg, weights=None)
    model.load_weights(str(weights))
    return model, cfg


def load_image(path: str | Path) -> np.ndarray:
    """Eğitimdeki ile aynı ön işleme: RGB, 224x224 bilinear, 0-255 float32.
    (EfficientNetB0 normalleştirmeyi kendi içinde yapar, burada 255'e bölünmez.)"""
    with Image.open(path) as img:
        img = img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
        return np.asarray(img, dtype="float32")


def predict_path(model, class_names: list[str], path: str | Path, top: int = 3):
    """Tek görüntü için (sınıf, güven %, [(sınıf, %), ...]) döndürür."""
    probs = np.asarray(model.predict(load_image(path)[None, ...], verbose=0)[0])
    order = np.argsort(probs)[::-1]
    ranked = [(class_names[i], float(probs[i]) * 100) for i in order[:top]]
    return ranked[0][0], ranked[0][1], ranked


def class_weight_dict(labels) -> dict[int, float]:
    """Dengesiz sınıflar için 'balanced' sınıf ağırlıkları."""
    from sklearn.utils import class_weight

    labels = np.asarray(labels)
    classes = np.unique(labels)
    w = class_weight.compute_class_weight("balanced", classes=classes, y=labels)
    return {int(c): float(x) for c, x in zip(classes, w)}


def check_dataset(data_dir: Path = DATA_DIR, min_per_class: int = 2) -> dict[str, dict[str, int]]:
    """Klasör düzenini doğrular ve {bölüm: {sınıf: görüntü sayısı}} döndürür.
    Sorun varsa eğitime başlamadan önce anlaşılır bir hata verir."""
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    counts: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        d = Path(data_dir) / split
        if not d.is_dir():
            if split == "test":
                continue
            found = sorted(p.name for p in Path(data_dir).iterdir()) if Path(data_dir).is_dir() else []
            raise FileNotFoundError(f"{d} yok. {data_dir} içinde bulunanlar: {found}. Beklenen: train/ ve val/")
        counts[split] = {
            c.name: sum(1 for f in c.iterdir() if f.suffix.lower() in exts)
            for c in sorted(d.iterdir()) if c.is_dir()
        }
        if not counts[split]:
            raise ValueError(f"{d} içinde sınıf klasörü yok (ör. {d}/normal/*.jpg)")
        empty = [c for c, n in counts[split].items() if n < min_per_class]
        if empty:
            raise ValueError(f"{d} içinde görüntüsü olmayan/az olan sınıflar: {empty}")
    base = sorted(counts["train"])
    for split, c in counts.items():
        if sorted(c) != base:
            raise ValueError(f"{split} ve train sınıfları farklı: {sorted(c)} <-> {base}")
    return counts


def eval_dir(data_dir: Path = DATA_DIR) -> Path:
    """Rapor için test klasörü varsa onu, yoksa val'i seçer (val iyimser sonuç verir)."""
    test = data_dir / "test"
    if test.is_dir():
        return test
    print(
        "UYARI: veri_seti/test yok, metrikler doğrulama (val) setinde hesaplanıyor. "
        "En iyi epoch da bu sette seçildiği için sonuçlar olduğundan iyi çıkar. "
        "Ayrı test seti için: python split_test.py --apply"
    )
    return data_dir / "val"


def eval_generator(directory: Path, batch_size: int = 32):
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    return ImageDataGenerator().flow_from_directory(
        str(directory),
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
        interpolation="bilinear",
    )
