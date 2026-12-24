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
4. **Özellik Çıkarımı (Feature Engineering — `src/features.py`):** Ham URL metninden toplam **20 özellik** (19 sayısal + 1 kategorik) çıkarılmıştır:
   - **Uzunluk özellikleri:** `url_length`, `hostname_length`, `path_length`, `query_length`
   - **Karakter sayıları ve oranları:** `dot_count`, `hyphen_count`, `underscore_count`, `slash_count`, `question_count`, `equal_count`, `at_count`, `digit_count`, `digit_ratio`
   - **Yapısal ve anlamsal sinyaller:** `subdomain_count`, `has_ip`, `has_digit_in_domain`, `suspicious_word_count` (*login, verify, secure, paypal, webscr* vb.), `is_shortener`, `url_entropy` (Shannon entropisi)
   - **Kategorik özellik:** `tld_group` (`.com`, `.org`, `.net`, `.tk`, `.xyz`, `other` vb.)
5. **Kodlama (Encoding):**
   - Hedef değişken için **Label Encoding** (`good → 0`, `bad → 1`).
   - `tld_group` nominal (sırasız) kategorik bir değişken olduğu için **One-Hot Encoding** (`OneHotEncoder(handle_unknown="ignore")`) tercih edilmiştir.
6. **Veri Sızıntısını (Data Leakage) Önleme:**
   - Temizlenmiş verinin tamamı (506.120 URL) kullanılmış, **önce** katmanlı (stratified) `%80 Eğitim (404.896)` / `%20 Test (101.224)` ayrımı yapılmıştır.
   - `StandardScaler` ve `OneHotEncoder` işlemleri Scikit-learn `Pipeline` ve `ColumnTransformer` içine alınarak **eğitim verisine (`X_train`) `fit` ve `transform` (`fit_transform`)**, test verisine (`X_test`) ise yalnızca `transform` uygulanmıştır.
7. **Sınıf Dengesizliği (Imbalanced Data):**
   - Veri setinde **%77.55 Güvenli (392.503)** ve **%22.45 Phishing (113.617)** dağılımı bulunmaktadır.
   - Bu dengesizliğe karşı başlangıçta Logistic Regression ve Random Forest modellerinde `class_weight="balanced"`, XGBoost modelinde `scale_pos_weight=3.455` (negatif/pozitif oranı) kullanılmıştır.
   - Sınıf ağırlığı daha sonra bir hiperparametre olarak aranmıştır. En yüksek F1-Score, Logistic Regression ve Random Forest'ta ağırlıksız (`class_weight=None`), XGBoost'ta ise daha düşük bir ağırlıkla (`scale_pos_weight=1.4`) elde edilmiştir. Yüksek ağırlık daha çok phishing yakalamakta, ancak yanlış alarmları da belirgin biçimde artırmaktadır.

---

## 3. Model Geliştirme ve Algoritma Seçimi

Farklı algoritma ailelerinin doğrusal olmayan URL desenlerindeki başarısını karşılaştırmak amacıyla **4 farklı makine öğrenmesi algoritması** seçilmiştir:

1. **Logistic Regression** *(Doğrusal Model)*: Temel referans (baseline) model olarak seçilmiştir. Katsayılar ölçeğe duyarlı olduğu için `StandardScaler` uygulanmıştır.
2. **K-Nearest Neighbors (KNN)** *(Mesafe Tabanlı)*: Komşular mesafeye göre belirlendiği için özelliklerin aynı ölçekte olması gerekir; bu nedenle `StandardScaler` uygulanmıştır.
3. **Random Forest** *(Bagging / Topluluk Öğrenmesi)*: Çok sayıda karar ağacını paralel eğiterek varyansı azaltır. Ağaç tabanlı olduğu için ölçeklendirme gerektirmez.
4. **XGBoost** *(Gradient Boosting)*: Hataları ardışık olarak düzelten güçlendirilmiş ağaç topluluğudur. Ağaç tabanlı olduğu için ölçeklendirme gerektirmez.

---

## 4. Hiperparametre Optimizasyonu ve Çapraz Doğrulama

Overfitting'i önlemek ve en iyi genelleme performansını seçmek amacıyla **Stratified K-Fold Çapraz Doğrulama (Cross-Validation)** kullanılmıştır. Optimizasyon metriği olarak dengesiz veri setlerinde Precision ve Recall dengesini ölçen **F1-Score** seçilmiştir. Test seti bu aşamada hiç kullanılmamıştır.

Her kombinasyonu tüm veride denemek çok uzun süreceği için arama, eğitim verisinden alınan 60.000 satırlık katmanlı örneklemde yapılmış, son kararlar ise eğitim verisinin tamamında (404.896 URL) verilmiştir. Aramanın adımları `notebooks/02_hyperparameter_tuning_extra.ipynb` dosyasında ayrıntılı olarak açıklanmıştır:

| Adım | Veri | Yöntem | Kapsam |
|---|---:|---|---|
| 1. Geniş arama | 60.000 | `RandomizedSearchCV` (Random Forest: 30, XGBoost: 60 kombinasyon), `GridSearchCV` (Logistic Regression: 10, KNN: 16 kombinasyon) | 5 kat |
| 2. Aday karşılaştırma | 404.896 | Random Forest ve XGBoost'un en iyi 3 adayı ve başlangıç ayarı | 3 kat |
| 3. Dar arama | 60.000 | `GridSearchCV` (Random Forest ve XGBoost: 24'er kombinasyon) | 5 kat |
| 4. Son karar | 404.896 | Her `max_depth` değerinin en iyi 2 adayı | 3 kat |

Random Forest ve XGBoost'un parametre uzayı geniş olduğu için önce rastgele arama, ardından umut veren bölgede ızgara araması yapılmıştır. Parametre uzayı küçük olan Logistic Regression ve KNN'de tüm kombinasyonlar ilk adımda taranmıştır.

### Optimizasyonun Etkisi (tüm eğitim verisi, 3 katlı CV F1)

| Model | Başlangıç ayarı | 2. adımın kazananı | 4. adımın kazananı |
|---|---:|---:|---:|
| Random Forest | 0.8513 | 0.8596 | **0.8633** |
| XGBoost | 0.8265 | 0.8630 | **0.8703** |

60.000 satırlık örneklem, tüm veri için uygun ağaç derinliğini doğru sıralayamamıştır: XGBoost'un son kazananı `max_depth=14`, dar aramada ilk kez 7. sırada yer alırken tüm eğitim verisinde birinci olmuştur. Son kararın tüm veride verilmesinin nedeni budur.

### Bulunan En İyi Hiperparametreler
- **Logistic Regression:** `C=100, class_weight=None`
- **KNN:** `n_neighbors=7, p=1` (Manhattan mesafesi), `weights='distance'`
- **Random Forest:** `n_estimators=200, max_depth=None, max_features=0.4, min_samples_split=5, min_samples_leaf=1, max_samples=None, class_weight=None`
- **XGBoost:** `n_estimators=500, max_depth=14, learning_rate=0.05, scale_pos_weight=1.4, colsample_bytree=0.8, gamma=0.1, subsample=1.0, min_child_weight=1, reg_lambda=1`

---

## 5. Model Değerlendirme ve Karşılaştırma

Seçilen ayarlarla tüm eğitim verisinde eğitilen modellerin, ayrılmış **101.224 kayıtlık test seti** üzerindeki sonuçları aşağıdadır:

| Algoritma | CV F1 | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Eğitim Süresi |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7267 | 0.8944 | 0.8525 | 0.6404 | 0.7314 | 0.9131 | 3.17 sn |
| K-Nearest Neighbors | 0.8529 | 0.9403 | 0.8969 | 0.8292 | 0.8617 | 0.9530 | 0.31 sn |
| Random Forest | 0.8633 | 0.9441 | **0.9089** | 0.8347 | 0.8702 | 0.9741 | 82.59 sn |
| **XGBoost** | **0.8703** | **0.9460** | 0.9024 | **0.8513** | **0.8761** | **0.9785** | 13.27 sn |

*CV F1, eğitim verisinin tamamında 3 katlı çapraz doğrulama ortalamasıdır. Eğitim süresi, seçilen ayarlarla tek bir eğitimin süresidir; hiperparametre araması dahil değildir. KNN eğitim sırasında yalnızca veriyi sakladığı için süresi kısadır, asıl maliyeti tahmin sırasında ortaya çıkar.*

### Sonuçların Yorumlanması
- **Doğrusal vs Doğrusal Olmayan Modeller:** Logistic Regression (F1: 0.7314), URL uzunluğu, entropi, şüpheli kelime ve TLD arasındaki karmaşık doğrusal olmayan ilişkileri yakalamakta diğer modellere göre belirgin biçimde geride kalmıştır.
- **Precision–Recall Dengesi:** Phishing tespitinde zararlı bir siteyi "güvenli" olarak kaçırmak (**False Negative**) kullanıcı güvenliği açısından kritik risk taşır. Test setindeki 22.723 phishing URL'sinden XGBoost 3.379, Random Forest 3.755, KNN 3.881, Logistic Regression ise 8.171 tanesini kaçırmıştır. Random Forest en yüksek Precision değerine (0.9089) sahiptir ve en az yanlış alarmı üretmiştir (1.902; XGBoost: 2.091).
- **En İyi Model Seçimi:** **XGBoost**, en yüksek çapraz doğrulama skoruna (CV F1: 0.8703) sahip olduğu için final model olarak seçilmiştir. Test setinde de en yüksek **F1-Score (0.8761)**, **Accuracy (0.9460)**, **Recall (0.8513)** ve **ROC-AUC (0.9785)** değerlerini vermiştir. Random Forest (F1: 0.8702) çok yakın ikincidir; aradaki fark küçük ancak çapraz doğrulama ve test setinde tutarlıdır. XGBoost ayrıca yaklaşık 6 kat daha hızlı eğitilmektedir.
- **Özellik Önemi (Feature Importance):** Her iki ağaç tabanlı modelde de en belirleyici özellik şüpheli kelime sayısıdır (`suspicious_word_count`; XGBoost: 0.338, Random Forest: 0.217). Sonraki sıralarda modeller ayrışmaktadır: XGBoost'ta alan adı uzantıları (`.edu` 0.078, `.ru` 0.063, `.br` 0.063), Random Forest'ta ise URL'nin yapısal özellikleri (`url_entropy` 0.088, `dot_count` 0.068, `path_length` 0.065, `digit_count` 0.064) öne çıkmaktadır. İki modelin önem skorları farklı yöntemlerle hesaplandığı için değerler doğrudan birbiriyle karşılaştırılmamalıdır.
- **Hiç Görülmemiş Siteler:** Rastgele ayrımda aynı siteye ait farklı URL'ler hem eğitim hem test setinde bulunabilir. Aynı alan adına ait tüm URL'ler aynı katta tutulduğunda (`notebooks/01_eda_ve_model_analizi.ipynb`, 6. bölüm) XGBoost'un çapraz doğrulama F1-Score değeri 0.8703'ten **0.8150** değerine düşmektedir. Modelin daha önce hiç karşılaşmadığı sitelerde beklenen başarısı bu nedenle test sonucundan daha düşüktür.
- **Veri Seti Kısıtı (Dataset Bias) Gözlemi:** `.tr` gibi yerel uzantılar veri setinde çok az temsil edilmektedir: 506.120 URL'den yalnızca 299'u `.tr` uzantılıdır ve bunların %90'ı phishing etiketlidir. Bu nedenle model, meşru `.tr` adreslerinde daha temkinli (yüksek risk) davranabilmektedir. Gerçek üretim sistemlerinde bu durum DNS/WHOIS yaşı ve içerik tabanlı sinyallerle desteklenebilir.

### Görseller

Görseller `notebooks/02_hyperparameter_tuning_extra.ipynb` tarafından üretilmiştir. İlk üç şekil test seti sonuçlarını, son ikisi eğitilen modellerin özellik önemlerini gösterir.

**Şekil 1.** Dört modelin performans metrikleri

<img src="images/model_comparison_hpt.png" alt="Model Karşılaştırma" width="600">

**Şekil 2.** ROC eğrileri ve AUC değerleri

<img src="images/roc_curves_hpt.png" alt="ROC Eğrileri" width="600">

**Şekil 3.** Karışıklık matrisleri

<img src="images/confusion_matrices_hpt.png" alt="Karışıklık Matrisleri" width="600">

**Şekil 4.** Özellik önemi: XGBoost (seçilen model)

<img src="images/feature_importance_hpt.png" alt="Özellik Önemi - XGBoost" width="600">

**Şekil 5.** Özellik önemi: Random Forest

<img src="images/feature_importance_random_forest_hpt.png" alt="Özellik Önemi - Random Forest" width="600">

---

## 6. Web Uygulaması ve Sistem Mimarisi

5. bölümde seçilen XGBoost modeli, ön işleme adımıyla birlikte tek bir Scikit-learn `Pipeline` olarak eğitilmiş ve tekrar tekrar eğitilmemesi için `joblib.dump(..., compress=3)` ile `models/best_model.joblib` dosyasına kaydedilmiştir (~11 MB). Web uygulaması bu dosyayı kullanır.

### Çıkarım Hattı (Inference Pipeline)
```text
Kullanıcı Arayüzü (HTML/CSS/JS)
        │  POST /api/predict {"url": "..."}
        ▼
FastAPI Backend (app/main.py)
        │  extract_url_features(url) [src/features.py]
        ▼
Kayıtlı ML Pipeline (models/best_model.joblib)
        │  ColumnTransformer.transform() → XGBClassifier.predict_proba()
        ▼
JSON Yanıt (Tahmin, Phishing Olasılığı %, Risk Seviyesi, 20 Özellik, Açıklayıcı Sinyaller)
```

### Web Uygulaması Özellikleri
1. **Canlı URL Analizi:** Tek tıkla örnek test butonları, anlık phishing olasılık göstergesi, risk seviyesi, insan tarafından okunabilir risk/güven sinyalleri ve çıkarılan 20 özelliğin tam dökümü.
2. **Toplu URL Tarama:** Aynı anda 50'ye kadar URL'nin taranıp özet tablo halinde sunulması.
3. **Model Karşılaştırma Paneli:** Veri seti istatistikleri, 4 modelin canlı metrik tablosu ve ROC/Confusion Matrix/Feature Importance grafikleri.
4. **Sistem Mimarisi Sekmesi:** Uygulamanın çalışma mantığının ve ML tasarım kararlarının özet görünümü.
