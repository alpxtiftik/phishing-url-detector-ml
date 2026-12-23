# PhishGuard ML — Makine Öğrenmesi Tabanlı Phishing URL Tespit Sistemi

Bu proje, **Introduction to Machine Learning** dönem projesi kapsamında geliştirilmiş uçtan uca bir **Oltalama (Phishing) URL Tespiti** makine öğrenmesi ve web uygulamasıdır.

## Grup Üyeleri
- **Ad Soyad 1** — Öğrenci No: `...` *(Veri Ön İşleme, Model Geliştirme & Optimizasyon)*
- **Ad Soyad 2** — Öğrenci No: `...` *(Web Uygulaması, API Entegrasyonu & Raporlama)*

> **Not:** Teslim öncesi grup üyelerinin ad-soyad ve öğrenci numaralarını güncellemeyi unutmayın.

---

## Veri Seti
- **Kaynak:** Kaggle — [Phishing Site URLs (`taruntiwarihp/phishing-site-urls`)](https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls)
- **Ham Veri:** 549.346 URL (`good` / `bad`)
- **Temizleme Sonrası:** 42.154 tekrar eden (duplicate) ve 1.072 bozuk/ASCII dışı satır temizlenerek **506.120** benzersiz URL elde edilmiştir.
- **Eğitim/Test Ayrımı:** 60.000 katmanlı (stratified) örneklem üzerinde **%80 Eğitim (48.000)** ve **%20 Test (12.000)** ayrımı uygulanmıştır (Phishing oranı: **%22.45**).

---

## Model Karşılaştırma Sonuçları (Test Seti)

Tüm modeller **5-Katlı Stratified K-Fold Çapraz Doğrulama** ve hiperparametre optimizasyonu (`GridSearchCV` / `RandomizedSearchCV`) ile eğitilmiştir.

| Algoritma | Model Ailesi | Optimizasyon | CV F1 | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Doğrusal (Scaling Gerekli) | GridSearchCV | 0.7100 | 0.8603 | 0.6607 | 0.7769 | 0.7141 | 0.9088 |
| K-Nearest Neighbors | Mesafe Tabanlı (Scaling Gerekli) | GridSearchCV | 0.8077 | 0.9224 | **0.8678** | 0.7721 | 0.8171 | 0.9372 |
| **Random Forest (En İyi)** | **Bagging / Ağaç (Scaling Gereksiz)** | **RandomizedSearchCV** | **0.8277** | **0.9238** | 0.8101 | 0.8630 | **0.8357** | 0.9676 |
| XGBoost | Boosting / Ağaç (Scaling Gereksiz) | RandomizedSearchCV | 0.8278 | 0.9213 | 0.7978 | **0.8701** | 0.8324 | **0.9679** |

---

## Proje Klasör Yapısı

```text
phishing-url-detector-ml/
├── app/
│   ├── main.py                  # FastAPI backend (/api/predict, /api/predict/batch, /api/metrics)
│   └── static/                  # Modern web arayüzü (index.html, style.css, app.js)
├── data/                        # Kaggle CSV dosyası (git'te hariç tutulur)
├── models/
│   ├── best_model.joblib        # Kayıtlı en iyi ML Pipeline (Ön İşleme + Random Forest)
│   ├── model_metrics.json       # Tüm modellerin değerlendirme metrikleri
│   ├── model_comparison.png     # Metrik karşılaştırma grafiği
│   ├── roc_curves.png           # ROC eğrileri ve AUC skorları
│   ├── confusion_matrices.png   # 4 modelin karışıklık matrisleri
│   └── feature_importance.png   # En önemli 15 URL özelliği
├── notebooks/
│   └── 01_eda_ve_model_analizi.ipynb
├── report/
│   └── proje_raporu.md          # Detaylı proje raporu
├── src/
│   ├── features.py              # Eğitim ve çıkarım için ortak URL özellik çıkarıcı (20 özellik + Homograph/Typosquatting)
│   └── train.py                 # Uçtan uca eğitim, optimizasyon ve değerlendirme scripti
├── requirements.txt
└── README.md
```

---

## Kurulum ve Çalıştırma

### 1. Ortamı Hazırlama
```bash
git clone <repo-url>
cd phishing-url-detector-ml

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Web Uygulamasını Başlatma (Hazır Eğitilmiş Model ile)
Eğitilmiş en iyi model (`models/best_model.joblib`) repoda hazırdır. Doğrudan web uygulamasını başlatabilirsiniz:
```bash
uvicorn app.main:app --reload
```
Tarayıcıdan **[http://127.0.0.1:8000](http://127.0.0.1:8000)** adresine giderek canlı URL analizi, toplu tarama ve model karşılaştırma panellerini kullanabilirsiniz.

### 3. Modelleri Sıfırdan Yeniden Eğitmek İsterseniz
1. Kaggle'dan [`phishing_site_urls.csv`](https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls) dosyasını indirip `data/phishing_site_urls.csv` konumuna yerleştirin.
2. Eğitim scriptini çalıştırın:
```bash
python -m src.train
```

---

## API Uç Noktaları
- `GET /` — Web kullanıcı arayüzü
- `GET /api/health` — Sistem ve model durumu
- `GET /api/metrics` — Veri seti istatistikleri ve 4 modelin karşılaştırma metrikleri
- `POST /api/predict` — Tekil URL analizi (`{"url": "https://..."}`)
- `POST /api/predict/batch` — Toplu URL analizi (`{"urls": ["...", "..."]}`)
