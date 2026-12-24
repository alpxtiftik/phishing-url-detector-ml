# PhishGuard ML — Phishing URL Tespit Sistemi

Bu proje, **Introduction to Machine Learning** dönem projesi kapsamında geliştirilmiş uçtan uca bir **Oltalama (Phishing) URL Tespiti** makine öğrenmesi ve web uygulamasıdır.

## Grup Üyeleri
- **Ahmet Alp Tiftik** — Öğrenci No: `1306220054`
- **Zafer Güralp Akdarma** — Öğrenci No: `1306230103`

---

## Veri Seti
- **Kaynak:** Kaggle — [Phishing Site URLs (`taruntiwarihp/phishing-site-urls`)](https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls)
- **Ham Veri:** 549.346 URL, (`good` / `bad`) olarak sınıflandırılmıştır
- **Temizleme Sonrası:** 42.154 tekrar eden (duplicate) ve 1.072 bozuk/ASCII dışı satır temizlenerek **506.120** URL ile algoritma çalıştırılmıştır.
- **Eğitim/Test Ayrımı:** Temizlenmiş verinin tamamında katmanlı (stratified) **%80 Eğitim (404.896)** ve **%20 Test (101.224)** ayrımı uygulanmıştır (Phishing oranı: **%22.45**).

---

## Model Karşılaştırma Sonuçları (Test Seti)

Projenin modeli **XGBoost**'tur. Hiperparametreler `GridSearchCV` / `RandomizedSearchCV` ile, 60.000 URL'lik örneklemde aranmış; Random Forest ve XGBoost için son karar eğitim verisinin tamamında verilmiştir ([ayrıntılar](notebooks/02_hyperparameter_tuning_extra.ipynb)).

| Algoritma | Model Ailesi | Optimizasyon | CV F1 | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Doğrusal (Scaling Gerekli) | GridSearchCV | 0.7267 | 0.8944 | 0.8525 | 0.6404 | 0.7314 | 0.9131 |
| K-Nearest Neighbors | Mesafe Tabanlı (Scaling Gerekli) | GridSearchCV | 0.8529 | 0.9403 | 0.8969 | 0.8292 | 0.8617 | 0.9530 |
| Random Forest | Bagging / Ağaç (Scaling Gereksiz) | RandomizedSearchCV + GridSearchCV | 0.8633 | 0.9441 | **0.9089** | 0.8347 | 0.8702 | 0.9741 |
| **XGBoost (En İyi)** | **Boosting / Ağaç (Scaling Gereksiz)** | **RandomizedSearchCV + GridSearchCV** | **0.8703** | **0.9460** | 0.9024 | **0.8513** | **0.8761** | **0.9785** |

CV F1, eğitim verisinin tamamında 3-Katlı Stratified K-Fold Çapraz Doğrulama ortalamasıdır; model bu değere göre seçilmiştir. Diğer metrikler test setinde ölçülmüştür.

> Rastgele ayrımda aynı siteye ait farklı URL'ler hem eğitim hem test setinde bulunabilir. Modelin hiç görmediği sitelerde XGBoost'un CV F1 değeri **0.8150**'dir ([01 numaralı notebook](notebooks/01_eda_ve_model_analizi.ipynb), 6. bölüm).

---

## Proje Klasör Yapısı

```text
phishing-url-detector-ml/
├── app/
│   ├── main.py                  # FastAPI backend (/api/predict, /api/predict/batch, /api/metrics)
│   └── static/                  # Modern web arayüzü (index.html, style.css, app.js)
├── data/                        # Kaggle CSV dosyası (git'te hariç tutulur)
├── models/
│   ├── best_model.joblib        # Kayıtlı en iyi ML Pipeline (Ön İşleme + XGBoost)
│   ├── model_metrics.json       # Tüm modellerin değerlendirme metrikleri
│   ├── model_comparison.png     # Metrik karşılaştırma grafiği
│   ├── roc_curves.png           # ROC eğrileri ve AUC skorları
│   ├── confusion_matrices.png   # 4 modelin karışıklık matrisleri
│   └── feature_importance.png   # XGBoost için en önemli 15 URL özelliği
├── notebooks/
│   ├── 01_eda_ve_model_analizi.ipynb           # Veri analizi ve 4 modelin final ayarlarla karşılaştırması
│   ├── 02_hyperparameter_tuning_extra.ipynb    # Hiperparametre araması (adım adım açıklamalı)
│   ├── images_eda/              # 01'in ürettiği grafikler
│   └── images_hpt/              # 02'nin ürettiği grafikler
├── report/
│   ├── proje_raporu.md          # Detaylı proje raporu
│   └── images/                  # Raporun görselleri (02 tarafından aktarılır)
├── src/
│   ├── features.py              # Eğitim ve çıkarım için ortak URL özellik çıkarıcı (20 özellik + Homograph/Typosquatting)
│   └── train.py                 # Seçilmiş hiperparametrelerle eğitim ve değerlendirme scripti
├── requirements.txt
└── README.md
```

---

## Kurulum ve Çalıştırma

### 1. Ortamı Hazırlama
Python **3.12 veya üzeri** gerekir: kayıtlı model scikit-learn 1.10 ve XGBoost 3.5 ile oluşturulmuştur.

```bash
git clone https://github.com/alpxtiftik/phishing-url-detector-ml.git
cd phishing-url-detector-ml

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Web Uygulamasını Başlatma (Hazır Eğitilmiş Model ile)
Eğitilmiş en iyi model (`models/best_model.joblib`) repoda hazırdır. Doğrudan web uygulamasını başlatabilirsiniz:
```bash
uvicorn app.main:app --reload
```
Tarayıcıdan **[http://127.0.0.1:8000](http://127.0.0.1:8000)** adresine giderek canlı URL analizi, toplu tarama ve model karşılaştırma panellerini kullanabilirsiniz.

### 3. Modelleri Sıfırdan Yeniden Eğitmek İsterseniz
1. Kaggle'dan [`phishing_site_urls.csv`](https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls) dosyasını indirin, proje kökünde `data/` klasörünü oluşturup `data/phishing_site_urls.csv` konumuna yerleştirin.
2. Eğitim scriptini çalıştırın:
```bash
python -m src.train
```
Script, 4 modeli seçilmiş hiperparametrelerle tüm veride eğitir, en yüksek CV F1 değerine sahip modeli `models/best_model.joblib` olarak kaydeder ve `models/` içindeki metrikleri ve grafikleri yeniler (yaklaşık 20 dakika). Hiperparametre aramasını yinelemek için `notebooks/02_hyperparameter_tuning_extra.ipynb` dosyasını çalıştırın (yaklaşık 1 saat).

---

## API Uç Noktaları
- `GET /` — Web kullanıcı arayüzü
- `GET /api/health` — Sistem ve model durumu
- `GET /api/metrics` — Veri seti istatistikleri ve 4 modelin karşılaştırma metrikleri
- `POST /api/predict` — Tekil URL analizi (`{"url": "https://..."}`)
- `POST /api/predict/batch` — Toplu URL analizi (`{"urls": ["...", "..."]}`)
