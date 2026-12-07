# Akciğer Hastalığı Sınıflandırma (EfficientNetB0)

Göğüs görüntülerini 5 sınıfa ayıran bir transfer öğrenme projesi: `bacterial`, `corona virus`, `normal`, `tuberculosis`, `viral`.

> **Uyarı:** Bu bir eğitim projesidir. Tıbbi tanı koymaz, doktor değerlendirmesinin yerini tutmaz.

## En kolay yol: Google Colab

1. Veri setini zip yapıp Drive'a yükle (`train/` ve `val/` klasörleri içinde, her birinin altında sınıf klasörleri).
2. `Lung_Colab.ipynb` dosyasını Colab'da aç, **Çalışma zamanı → T4 GPU** seç.
3. "Ayarlar" hücresinde `DATA_SRC` yolunu düzelt, **Tümünü çalıştır**.

Defter sırasıyla: GPU kontrolü → kodu indirme ve testler → veri seti hazırlama/doğrulama → sızıntı denetimi → ayrı test seti → iki aşamalı eğitim → rapor ve grafikler → Grad-CAM yapar. Çıktılar Drive'daki `OUT_DIR` klasörüne yazılır; oturum kopsa bile ağırlıklar kalır (`RESUME = True` ile devam edilir).

## Kendi bilgisayarında

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Veri seti düzeni:

```
veri_seti/
  train/<sınıf adı>/*.jpg
  val/<sınıf adı>/*.jpg
  test/<sınıf adı>/*.jpg     (isteğe bağlı, split_test.py oluşturur)
```

| Adım | Komut |
|---|---|
| Veri sızıntısı denetimi | `python check_leakage.py` (rapor: `outputs/leakage_report.csv`; `--quarantine` şüpheli val/test dosyalarını taşır, silmez) |
| Ayrı test seti oluştur | `python split_test.py` önizler, `--apply` val'in yarısını test'e **taşır** |
| Eğit (iki aşamalı) | `python train.py` (kısa deneme: `--epochs1 2 --epochs2 3`) |
| Yeniden değerlendir | `python evaluate.py` |
| Isı haritası (Grad-CAM) | `python gradcam.py --data veri_seti` veya `python gradcam.py resim.jpg` |
| Tahmin | `python predict.py resim.jpg` |
| Arayüz | `python app.py` (resim seç, isteğe bağlı ısı haritası) |
| Testler | `pytest` |

GPU yoksa eğitim çok yavaştır.

## Nasıl çalışıyor

- **İki aşamalı eğitim:** 1. aşamada taban model dondurulur, yalnızca başlık eğitilir (Adam, 1e-3). 2. aşamada tabanın son 20 katmanı (BatchNorm hariç) açılıp düşük öğrenme oranıyla (5e-5) ince ayar yapılır. En iyi doğrulama doğruluğuna sahip ağırlık kaydedilir.
- **Tek model tanımı:** `common.py`. Eğitim, değerlendirme, tahmin ve arayüz aynı yapıyı kullanır; sınıf adları ve yapı `outputs/lung_model_meta.json` ile eğitimden arayüze taşınır.
- **Tek ön işleme:** RGB, 224×224 bilinear, 0-255 (EfficientNetB0 normalleştirmeyi kendi içinde yapar).
- **Dürüst değerlendirme:** `test/` varsa metrikler orada hesaplanır. Yoksa val'de hesaplanır ve program bunu uyarıyla söyler (en iyi epoch val'e göre seçildiği için sonuç iyimser olur).
- **Çıktılar** (`outputs/`): `lung_model.weights.h5`, `lung_model_meta.json`, `report.txt`, `metrics.json`, `training_curves.png`, `confusion_matrix.png`, `confusion_matrix_normalized.png`, `wrong_*.png`, `gradcam/`.

## Neler test edildi, neler edilmedi

`pytest` TensorFlow gerektirmeyen mantığı kapsar: görüntü ön işleme, meta dosyası, tahmin sıralaması, sınıf ağırlıkları, veri seti doğrulama, test seti bölme, sızıntı denetimi, Colab veri hazırlama, ısı haritası bindirme ve `train.py`'nin akışı (sahte modelle).
**Gerçek model eğitimi, Grad-CAM hesabı ve arayüz bu repoda otomatik test edilmedi**; ilk gerçek çalıştırma sırasında hata çıkarsa bildir. `python train.py --epochs1 1 --epochs2 1` ile kısa deneme yap.

## Bilinen sınırlar

- `check_leakage.py` birebir ve çok benzer kopyaları yakalar; **aynı hastaya ait farklı görüntüleri** yakalayamaz. Veri seti hasta bilgisi veriyorsa bölmeyi hastaya göre yap.
- Isı haritası açıklama aracıdır; model akciğere mi yoksa yazı/işarete mi bakıyor görmek için kullan, doğruluk kanıtı değildir.
- Veri seti kaynağı ve lisansı burada belirtilmemiştir; yayımlarken ekle.
