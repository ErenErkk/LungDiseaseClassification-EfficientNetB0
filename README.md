# Akciğer Hastalığı Sınıflandırma (EfficientNetB0)

Göğüs röntgenini 4 sınıfa ayıran transfer öğrenme projesi: `COVID19`, `NORMAL`, `PNEUMONIA`, `TURBERCULOSIS` (sınıf adı veri setindeki yazımdır).

> **Uyarı:** Bu bir eğitim projesidir. Tıbbi tanı koymaz, doktor değerlendirmesinin yerini tutmaz.

## Son sonuç (Colab, T4, 5+12 epoch)

Sızıntısı azaltılmış ayrı test setinde (1069 görüntü): doğruluk **%93.6**, F1 **0.936**, MCC 0.89. Test ile train arasında hâlâ yaklaşık %9 "benzer" görüntü kaldığı için gerçek başarı bundan biraz düşük olabilir. Model ve rapor dosyaları Google Drive'da `lung_outputs/` klasöründedir.

## Klasör düzeni

| Yol | Ne işe yarar |
|---|---|
| `Lung_Colab.ipynb` | Colab'da tek tıkla çalışan defter (indir → böl → eğit → rapor → Grad-CAM) |
| `train.py` | İki aşamalı eğitim (hızlı RAM veri hattı `data_fast.py` ile) |
| `common.py` | Model tanımı, ön işleme, ortak yardımcılar (her şey buradan beslenir) |
| `data_fast.py` | Görüntüleri bir kez RAM'e okur, artırmayı GPU'da yapar |
| `regroup.py` | Benzer görüntüleri gruplayıp train/val/test'i yeniden böler (sızıntıyı önler) |
| `check_leakage.py` | Bölmeler arasındaki kopya/benzer görüntüleri raporlar |
| `evaluate.py`, `gradcam.py` | Metrikler/grafikler ve ısı haritası |
| `predict.py`, `app.py` | Tek resim tahmini ve Tkinter arayüzü |
| `colab_utils.py` | Colab'da veri hazırlama yardımcıları |
| `split_test.py` | İsteğe bağlı eski bölme aracı (artık `regroup.py` kullanılıyor) |
| `tests/` | `pytest` testleri |
| `outputs/` | Eğitilmiş model ve raporlar (git'e girmez; Drive'dan buraya konur) |
| `_kullanilmayan/` | Artık kullanılmayan eski dosyalar (silinmedi, sadece ayrıldı) |

## En kolay yol: Google Colab

1. Kaggle'dan API token oluştur; Colab'da 🔑 Gizli Anahtarlar'a `KAGGLE_API_TOKEN` adıyla ekle ("Notebook erişimi" açık).
2. `Lung_Colab.ipynb` dosyasını Colab'da aç, **Çalışma zamanı → T4 GPU** seç, **Tümünü çalıştır**.
3. Çıktılar Drive'daki `lung_outputs/` klasörüne yazılır.

Hızlı deneme için "Ayarlar" hücresinde `EPOCHS1, EPOCHS2 = 1, 1` yap. Veri seti: `jtiptj/chest-xray-pneumoniacovid19tuberculosis` (Kaggle). Bu sette train/test arasında çok sayıda yakın kopya vardı; `regroup.py` bunu gidermek için bölmeyi yeniden yapar.

## Modeli kendi bilgisayarında kullanmak

Drive'daki `lung_outputs/` içinden `lung_model.weights.h5` ve `lung_model_meta.json` dosyalarını proje içindeki `outputs/` klasörüne koy:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py                 # arayüz
python predict.py resim.jpg   # komut satırı
```

Eğitim için GPU gerekir; bilgisayarda eğitmek yavaştır, Colab önerilir.

## Nasıl çalışıyor

- **İki aşamalı eğitim:** önce taban dondurulur (Adam 1e-3), sonra son 20 katman (BatchNorm hariç) 5e-5 ile ince ayarlanır. En iyi val doğruluğuna sahip ağırlık kaydedilir.
- **Tek model tanımı:** eğitim, değerlendirme, tahmin ve arayüz `common.py`'deki aynı yapıyı kullanır; sınıf adları `lung_model_meta.json` ile taşınır.
- **Tek ön işleme:** RGB, 224×224 bilinear, 0-255 (EfficientNetB0 normalleştirmeyi kendi içinde yapar).
- **Dürüst değerlendirme:** metrikler ayrı `test/` setinde hesaplanır.

## Bilinen sınırlar

- Benzerlik denetimi birebir ve çok benzer kopyaları yakalar; **aynı hastaya ait farklı görüntüleri** yakalayamaz.
- Isı haritası açıklama aracıdır, doğruluk kanıtı değildir.
- Veri seti kaynağının lisansı burada belirtilmemiştir; yayımlarken kontrol et.
- Testler TensorFlow gerektirmeyen mantığı kapsar; gerçek eğitim Colab'da denendi.
