# Kişisel Koruyucu Ekipman (KKD / PPE) Tespit ve Raporlama Sistemi

Çok etiketli (**multi-label**) Evrişimli Sinir Ağı (CNN) kullanarak görsellerdeki kişisel koruyucu ekipmanları tespit eden, iş güvenliği uygunluğunu değerlendiren ve otomatik **PDF raporu** üreten masaüstü uygulamasıdır.

---

## Temel Özellikler

- **5 Sınıflı Çok Etiketli Tespit:** Görsel üzerinden aynı anda `Coverall` (Tulum), `Face_Shield` (Yüz Siperliği), `Gloves` (Eldiven), `Goggles` (Koruyucu Gözlük) ve `Mask` (Maske) varlığını olasılık değerleriyle tahmin eder.
- **Otomatik Uygunluk Değerlendirmesi:** Maske tespiti (`> 0.5`) ve en az 3 koruyucu ekipmanın bulunması kuralına göre `UYGUN` / `UYGUN DEGIL` kararı üretir ve gerekçesini raporlar.
- **Görselleştirme & PDF Raporlama:** Matplotlib ile sınıf olasılık grafiği oluşturur ve FPDF kullanarak giriş görseli, olasılık tablosu, uygunluk durumu ve ekipman açıklamalarını içeren çok sayfalı PDF raporu üretir.
- **Tkinter Masaüstü Arayüzü:** Görsel yükleme, önizleme, tahmin ve tek tıkla rapor üretme akışı sunar.

---

## Kullanılan Teknolojiler

- **Derin Öğrenme:** TensorFlow / Keras (`.h5` çok etiketli CNN modeli, `128×128` RGB giriş)
- **Görüntü İşleme:** OpenCV (`cv2`), Pillow (`PIL`)
- **Görselleştirme & Raporlama:** Matplotlib, FPDF
- **Arayüz:** Python Tkinter

---

## Kurulum ve Çalıştırma

1. Depoyu klonlayın ve dizine geçin:
   ```bash
   git clone https://github.com/Edanurkoroglu/ppe-detection-reporter.git
   cd ppe-detection-reporter
   ```

2. Sanal ortam oluşturup bağımlılıkları yükleyin:
   ```bash
   python -m venv venv
   venv\Scripts\activate      # Windows
   pip install -r requirements.txt
   ```

3. **Model Dosyasını İndirin:**
   `ppe_multi_label_cnn.h5` ağırlık dosyası boyutu (~75 MB) nedeniyle depo geçmişine dahil edilmemiştir. Sağdaki **Releases** bölümünden `ppe_multi_label_cnn.h5` dosyasını indirip `models/` klasörünün içine yerleştirin:
   ```text
   models/ppe_multi_label_cnn.h5
   ```

4. Uygulamayı başlatın:
   ```bash
   python app.py
   ```

---

## Proje Yapısı

```text
├── app.py              # Tkinter GUI, CNN çıkarımı, Matplotlib grafik ve FPDF rapor motoru
├── requirements.txt    # Python bağımlılıkları
├── input_images/       # Örnek test görselleri
├── models/             # Eğitilmiş .h5 model dosyası için hedef dizin (Releases'tan indirilir)
├── .gitignore
└── README.md
```

---

## Geliştirici

**Edanur Köroğlu** — Yazılım Mühendisliği
