# PhishGuard ML — Makine Öğrenmesi Tabanlı Phishing URL Tespiti Proje Raporu

**Ders:** Introduction to Machine Learning  
**Grup Üyeleri:** Ahmet Alp Tiftik (1306220054), Zafer Güralp Akdarma (1306230103)  
**Veri Seti:** Kaggle — [Phishing Site URLs (`taruntiwarihp/phishing-site-urls`)](https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls)

---

## 1. Problem Tanımı ve Veri Seti Seçimi

Oltalama (Phishing) saldırıları, kullanıcıları güvenilir kurumların (banka, e-posta, sosyal medya) taklit sitelerine yönlendirerek kimlik bilgilerini ele geçirmeyi hedefleyen en yaygın siber güvenlik tehditlerindendir. Geleneksel kara liste (blacklist) yöntemleri, yeni açılan sahte alan adlarını tespit etmekte gecikmektedir.

Bu projede problem, bir **İkili Sınıflandırma (Binary Classification)** problemi olarak tanımlanmıştır:
- **Girdi:** Ham bir web adresi (URL)
- **Çıktı:** `0` → Güvenli (`good`), `1` → Phishing / Zararlı (`bad`)

### Veri Seti Özeti
Kaggle üzerinden seçilen *Phishing Site URLs* veri seti başlangıçta **549.346** ham URL ve iki etiket (`good`, `bad`) içermektedir. Ham URL metni içerdiği için hem eğitimde hem de gerçek zamanlı web uygulamasında aynı özellik çıkarım kuralları uygulanabilmektedir.

---

## 2. Veri Ön İşleme ve Özellik Mühendisliği

Veri seti üzerinde yapılan keşifsel analiz (EDA) sonucunda aşağıdaki kritik ön işleme adımları uygulanmıştır:

1. **Tekrar Eden Kayıtların Temizlenmesi (Duplicate Removal):** Veri setinde **42.154** adet tekrar eden URL tespit edilmiş ve kaldırılmıştır. Bu adım yapılmadığı takdirde aynı URL hem eğitim hem test setine düşerek **veri sızıntısına (Data Leakage)** ve yapay olarak yüksek skorlara yol açmaktadır.
2. **Bozuk / Gürültülü Kayıtların Temizlenmesi:** Yazdırılabilir ASCII karakter seti dışında kontrol karakteri/ikili veri içeren veya geçersiz yapıdaki **1.072** satır temizlenmiştir. Temizleme sonrası **506.120** benzersiz URL kalmıştır.
3. **Şema Normalizasyonu (`http://` / `https://`):** Veri setindeki URL'lerin %99.98'i protokol şeması olmadan kaydedilmiştir. Web uygulamasında kullanıcılar genellikle `https://...` biçiminde adres yapıştırdığı için, eğitim ve çıkarım tutarlılığını korumak amacıyla şema öneki `normalize_url()` fonksiyonu ile normalize edilmiştir.
4. **Özellik Çıkarımı (Feature Engineering — `src/features.py`):** Ham URL metninden toplam **19 özellik** (18 sayısal + 1 kategorik) çıkarılmıştır:
   - **Uzunluk özellikleri:** `url_length`, `hostname_length`, `path_length`, `query_length`
   - **Karakter sayıları ve oranları:** `dot_count`, `hyphen_count`, `underscore_count`, `slash_count`, `question_count`, `equal_count`, `at_count`, `digit_count`, `digit_ratio`
   - **Yapısal ve anlamsal sinyaller:** `subdomain_count`, `has_ip`, `suspicious_word_count` (*login, verify, secure, paypal, webscr* vb.), `is_shortener`, `url_entropy` (Shannon entropisi)
   - **Kategorik özellik:** `tld_group` (`.com`, `.org`, `.net`, `.tk`, `.xyz`, `other` vb.)
5. **Kodlama (Encoding):**
   - Hedef değişken için **Label Encoding** (`good → 0`, `bad → 1`).
   - `tld_group` nominal (sırasız) kategorik bir değişken olduğu için **One-Hot Encoding** (`OneHotEncoder(handle_unknown="ignore")`) tercih edilmiştir.
6. **Veri Sızıntısını (Data Leakage) Önleme:**
   - 60.000 katmanlı (stratified) örneklem üzerinde **önce** `%80 Eğitim (48.000)` / `%20 Test (12.000)` ayrımı yapılmıştır.
   - `StandardScaler` ve `OneHotEncoder` işlemleri Scikit-learn `Pipeline` ve `ColumnTransformer` içine alınarak **yalnızca eğitim verisi (`X_train`) üzerinde `fit`**, test verisi (`X_test`) üzerinde yalnızca `transform` edilmiştir.
7. **Sınıf Dengesizliği (Imbalanced Data):**
   - Veri setinde **%77.55 Güvenli (46.531)** ve **%22.45 Phishing (13.469)** dağılımı bulunmaktadır.
   - Azınlık sınıfı olan Phishing örneklerinin gözden kaçırılmaması için Logistic Regression ve Random Forest modellerinde `class_weight="balanced"`, XGBoost modelinde `scale_pos_weight=3.455` (negatif/pozitif oranı) kullanılmıştır.

---

## 3. Model Geliştirme ve Algoritma Seçimi

Farklı algoritma ailelerinin doğrusal olmayan URL desenlerindeki başarısını karşılaştırmak amacıyla **4 farklı makine öğrenmesi algoritması** seçilmiştir:

1. **Logistic Regression** *(Doğrusal Model)*: Temel referans (baseline) model olarak seçilmiştir. Katsayılar ölçeğe duyarlı olduğu için `StandardScaler` uygulanmıştır.
2. **K-Nearest Neighbors (KNN)** *(Mesafe Tabanlı)*: Öklid mesafesi kullandığı için `StandardScaler` uygulanmıştır.
3. **Random Forest** *(Bagging / Topluluk Öğrenmesi)*: Çok sayıda karar ağacını paralel eğiterek varyansı azaltır. Ağaç tabanlı olduğu için ölçeklendirme gerektirmez.
4. **XGBoost** *(Gradient Boosting)*: Hataları ardışık olarak düzelten güçlendirilmiş ağaç topluluğudur. Ağaç tabanlı olduğu için ölçeklendirme gerektirmez.

---

## 4. Hiperparametre Optimizasyonu ve Çapraz Doğrulama

Overfitting'i önlemek ve en iyi genelleme performansını seçmek amacıyla **5-Katlı Stratified K-Fold Çapraz Doğrulama (Cross-Validation)** kullanılmıştır. Optimizasyon metriği olarak dengesiz veri setlerinde Precision ve Recall dengesini ölçen **F1-Score** seçilmiştir.

- **GridSearchCV (Izgara Araması):** Parametre uzayı küçük olan Logistic Regression (`C`) ve KNN (`n_neighbors`, `weights`) için tüm kombinasyonlar taranmıştır.
- **RandomizedSearchCV (Rastgele Arama):** Parametre uzayı geniş olan Random Forest (`n_estimators`, `max_depth`, `min_samples_split`) ve XGBoost (`n_estimators`, `max_depth`, `learning_rate`, `subsample`) için hesaplama maliyetini kontrol altında tutarak en iyi kombinasyonlar bulunmuştur.

### Bulunan En İyi Hiperparametreler
- **Logistic Regression:** `C=1.0`
- **KNN:** `n_neighbors=5, weights='distance'`
- **Random Forest:** `n_estimators=120, max_depth=25, min_samples_split=5`
- **XGBoost:** `n_estimators=250, max_depth=8, learning_rate=0.1, subsample=0.8`

---

## 5. Model Değerlendirme ve Karşılaştırma

Ayrılmış 12.000 kayıtlık test seti üzerindeki değerlendirme sonuçları aşağıdadır:

| Algoritma | CV F1 | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Eğitim Süresi |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7100 | 0.8603 | 0.6607 | 0.7769 | 0.7141 | 0.9088 | 8.12 sn |
| K-Nearest Neighbors | 0.8077 | 0.9224 | **0.8678** | 0.7721 | 0.8171 | 0.9372 | 8.31 sn |
| **Random Forest** | 0.8277 | **0.9238** | 0.8101 | 0.8630 | **0.8357** | 0.9676 | 36.66 sn |
| XGBoost | **0.8278** | 0.9213 | 0.7978 | **0.8701** | 0.8324 | **0.9679** | 22.64 sn |

### Sonuçların Yorumlanması
- **Doğrusal vs Doğrusal Olmayan Modeller:** Logistic Regression (F1: 0.7146), URL uzunluğu, entropi, şüpheli kelime ve TLD arasındaki karmaşık doğrusal olmayan ilişkileri yakalamakta ağaç tabanlı modellere göre geride kalmıştır.
- **Precision–Recall Dengesi:** Phishing tespitinde zararlı bir siteyi "güvenli" olarak kaçırmak (**False Negative**) kullanıcı güvenliği açısından kritik risk taşır. KNN yüksek Precision (0.8686) sunsa da Recall değeri (0.7628) düşüktür (639 phishing URL'sini kaçırmıştır).
- **En İyi Model Seçimi:** **Random Forest**, en yüksek **F1-Score (0.8332)** ve **Accuracy (0.9227)** değerleriyle, ayrıca yüksek **Recall (0.8593)** ve **ROC-AUC (0.9668)** performansı ile üretim (deployment) modeli olarak seçilmiştir. XGBoost ise en yüksek Recall (0.8705) ve ROC-AUC (0.9682) ile çok yakın ikinci olmuştur.
- **Özellik Önemi (Feature Importance):** Modelin kararlarında en belirleyici özellikler sırasıyla `suspicious_word_count` (0.125), `digit_count` (0.079), `path_length` (0.077), `dot_count` (0.072), `url_length` (0.071) ve `url_entropy` (0.070) olmuştur.
- **Veri Seti Kısıtı (Dataset Bias) Gözlemi:** Eğitim veri setindeki meşru URL'lerin büyük çoğunluğu alt sayfa (`path`) içerdiğinden ve `.tr` gibi yerel uzantılar az temsil edildiğinden, sadece kök alan adından oluşan kısa yerel adreslerde model daha temkinli (yüksek risk) davranabilmektedir. Gerçek üretim sistemlerinde bu durum DNS/WHOIS yaşı ve içerik tabanlı sinyallerle desteklenebilir.

### Görseller
![Model Karşılaştırma](../models/model_comparison.png)
![ROC Eğrileri](../models/roc_curves.png)
![Karışıklık Matrisleri](../models/confusion_matrices.png)
![Özellik Önemi](../models/feature_importance.png)

---

## 6. Web Uygulaması ve Sistem Mimarisi

Eğitilen en iyi Scikit-learn `Pipeline` (ön işleme + Random Forest modeli), tekrar tekrar eğitilmemesi için `joblib.dump(..., compress=3)` ile `models/best_model.joblib` dosyasına kaydedilmiştir (~13 MB).

### Çıkarım Hattı (Inference Pipeline)
```text
Kullanıcı Arayüzü (HTML/CSS/JS)
        │  POST /api/predict {"url": "..."}
        ▼
FastAPI Backend (app/main.py)
        │  extract_url_features(url) [src/features.py]
        ▼
Kayıtlı ML Pipeline (models/best_model.joblib)
        │  ColumnTransformer.transform() → RandomForest.predict_proba()
        ▼
JSON Yanıt (Tahmin, Phishing Olasılığı %, Risk Seviyesi, 19 Özellik, Açıklayıcı Sinyaller)
```

### Web Uygulaması Özellikleri
1. **Canlı URL Analizi:** Tek tıkla örnek test butonları, anlık phishing olasılık göstergesi, risk seviyesi, insan tarafından okunabilir risk/güven sinyalleri ve çıkarılan 19 özelliğin tam dökümü.
2. **Toplu URL Tarama:** Aynı anda 50'ye kadar URL'nin taranıp özet tablo halinde sunulması.
3. **Model Karşılaştırma Paneli:** Veri seti istatistikleri, 4 modelin canlı metrik tablosu ve ROC/Confusion Matrix/Feature Importance grafikleri.
4. **Sistem Mimarisi Sekmesi:** Uygulamanın çalışma mantığının ve ML tasarım kararlarının özet görünümü.
