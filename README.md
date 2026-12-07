# Akciğer Hastalığı Sınıflandırma (EfficientNetB0)

Göğüs görüntülerini 5 sınıfa ayıran bir transfer öğrenme projesi: `bacterial`, `corona virus`, `normal`, `tuberculosis`, `viral`.

> **Uyarı:** Bu bir eğitim projesidir. Tıbbi tanı koymaz, doktor değerlendirmesinin yerini tutmaz.

## Kurulum

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tkinter arayüzü için Python'un Tk desteği gerekir (macOS'ta python.org kurulumunda hazır gelir).

## Veri seti düzeni

```
veri_seti/
  train/<sınıf adı>/*.jpg
  val/<sınıf adı>/*.jpg
  test/<sınıf adı>/*.jpg     (isteğe bağlı, aşağıya bak)
```

`train` ve `val` içinde sınıf klasörleri aynı adlarda olmalı. Veri seti repoya eklenmez (`.gitignore`).

## Kullanım

| Adım | Komut |
|---|---|
| (İsteğe bağlı) Ayrı test seti oluştur | `python split_test.py` önizler, `python split_test.py --apply` val'in yarısını test'e taşır |
| Eğit | `python train.py` |
| Yeniden değerlendir | `python evaluate.py` |
| Tek/çoklu resim tahmini | `python predict.py resim.jpg` |
| Arayüz | `python app.py` |

Eğitim `outputs/` klasörüne şunları yazar: `lung_model.weights.h5` (ağırlıklar), `lung_model_meta.json` (sınıf adları ve model yapısı), `report.txt`, `confusion_matrix.png`, `training_curves.png`, `wrong_*.png`.
GPU yoksa eğitim çok yavaştır; Google Colab (GPU) önerilir. `--epochs 3` ile kısa deneme yapılabilir.

## Eski sürümden farklar

- Eğitim ve arayüz artık **aynı model tanımını** (`common.py`) kullanıyor. Eskiden arayüzdeki katman boyutları eğitimdekinden farklıydı ve ağırlık yüklenemiyordu.
- Model yapısı ve sınıf adları eğitim sırasında `lung_model_meta.json`'a yazılır, arayüz bunu okur; elle sınıf listesi tutulmaz.
- Görüntü ön işleme her yerde aynı: RGB, 224×224 bilinear, 0-255 (EfficientNetB0 normalleştirmeyi kendi içinde yapar). Eskiden eğitim, tek-resim tahmini ve arayüz farklı yöntemler kullanıyordu.
- Ağırlık dosyası `.weights.h5` uzantılı (Keras 3 bunu şart koşar).
- Ayrı test seti desteği. Test seti yoksa metrikler val üzerinde hesaplanır ve program bunu uyarıyla belirtir: en iyi epoch val'e göre seçildiği için sonuçlar iyimser olur.
- Grafikler pencere açmak yerine dosyaya kaydedilir (Colab ve sunucuda da çalışır).

## Testler

```bash
pytest
```

Testler TensorFlow gerektirmeyen kısımları (görüntü ön işleme, meta dosyası, tahmin sıralaması, sınıf ağırlıkları, test seti bölme) kapsar. Eğitim ve model kurulumu gerçek veriyle çalıştırılarak denenmelidir.

## Bilinen sınırlar

- Aynı hastaya ait görüntüler hem `train` hem `val` içinde olabilir; bu tür sızıntı kontrol edilmedi.
- Veri seti kaynağı ve lisansı burada belirtilmemiştir; yayımlarken ekle.
