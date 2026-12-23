"""URL özellik çıkarım (Feature Extraction) ve güvenlik sinyali modülü.

Eğitim (src/train.py) ve web uygulaması çıkarım hattı (app/main.py)
birebir aynı fonksiyonları kullanarak eğitim-çıkarım tutarlılığını sağlar.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import pandas as pd

# Phishing URL'lerinde sık geçen genel şüpheli anahtar kelimeler
SUSPICIOUS_WORDS = (
    "login",
    "signin",
    "verify",
    "verification",
    "update",
    "secure",
    "account",
    "banking",
    "confirm",
    "support",
    "webscr",
    "cmd",
    "admin",
    "free",
    "bonus",
    "wallet",
    "password",
    "credential",
    "wp-content",
    "wp-includes",
    "cgi-bin",
)

# Sadece kendi ana alan adı dışında (path/subdomain/sahte domain) geçtiğinde şüpheli sayılan markalar
BRAND_KEYWORDS = ("paypal", "ebay", "apple", "microsoft", "amazon")

# Bilinen URL kısaltıcı alan adları
SHORTENER_DOMAINS = {
    "bit.ly",
    "tinyurl.com",
    "goo.gl",
    "t.co",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "adf.ly",
    "bit.do",
    "shorte.st",
    "tiny.cc",
    "rb.gy",
}

# Typosquatting / Marka Taklidi tespiti için en çok hedeflenen markalar
PROTECTED_BRANDS = (
    "microsoft",
    "google",
    "paypal",
    "apple",
    "amazon",
    "facebook",
    "instagram",
    "netflix",
    "github",
    "linkedin",
    "whatsapp",
    "twitter",
    "youtube",
    "spotify",
    "dropbox",
    "adobe",
    "binance",
    "coinbase",
    "steam",
    "garanti",
    "isbank",
    "ziraatbank",
    "akbank",
    "yapikredi",
    "halkbank",
    "vakifbank",
    "turkiye",
    "sahibinden",
    "trendyol",
    "hepsiburada",
)

# Homograph (IDN) ve Leetspeak karakter eşlemeleri
CONFUSABLE_MAP = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
        "ı": "i",
        "İ": "i",
        "і": "i",  # Kiril i
        "а": "a",  # Kiril a
        "е": "e",  # Kiril e
        "о": "o",  # Kiril o
        "р": "p",  # Kiril p
        "с": "c",  # Kiril c
        "х": "x",  # Kiril x
        "у": "y",  # Kiril y
        "ѕ": "s",  # Kiril s
        "ɡ": "g",
    }
)

# One-Hot Encoding için en yaygın ve ayırt edici TLD grupları
KNOWN_TLDS = {
    "com",
    "org",
    "net",
    "edu",
    "gov",
    "co",
    "uk",
    "de",
    "fr",
    "ca",
    "au",
    "tr",
    "info",
    "biz",
    "ru",
    "it",
    "br",
    "pl",
    "cn",
    "xyz",
    "top",
    "tk",
    "ml",
    "ga",
    "cf",
    "gq",
    "php",
}

IP_PATTERN = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
SCHEME_PATTERN = re.compile(r"^https?://", re.IGNORECASE)

NUMERIC_FEATURES = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "dot_count",
    "hyphen_count",
    "underscore_count",
    "slash_count",
    "question_count",
    "equal_count",
    "at_count",
    "digit_count",
    "digit_ratio",
    "subdomain_count",
    "has_ip",
    "has_digit_in_domain",
    "suspicious_word_count",
    "is_shortener",
    "url_entropy",
]

CATEGORICAL_FEATURES = ["tld_group"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def normalize_url(url: str) -> str:
    """URL başındaki http(s):// ve isteğe bağlı www. önekini temizler, kök yol (/) tutarlılığı sağlar.

    HTTP'de 'example.com', 'www.example.com' ve 'https://example.com/' eşdeğerdir.
    """
    cleaned = str(url).strip()
    cleaned = SCHEME_PATTERN.sub("", cleaned)
    if cleaned.lower().startswith("www."):
        cleaned = cleaned[4:]
    if "/" not in cleaned and "?" not in cleaned:
        cleaned = cleaned + "/"
    return cleaned


def shannon_entropy(text: str) -> float:
    """Metindeki karakter dağılımının Shannon entropisini hesaplar."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _edit_distance(a: str, b: str) -> int:
    """İki kısa string arasındaki Levenshtein düzenleme mesafesini hesaplar."""
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def extract_hostname(url: str) -> str:
    """Ham URL'den portsuz hostname çıkarır."""
    norm = normalize_url(url)
    before_query = norm.split("?", 1)[0]
    host_port = before_query.split("/", 1)[0]
    return host_port.split(":", 1)[0].lower()


def detect_domain_spoofing(url: str) -> dict[str, Any]:
    """IDN / Homograph (ASCII dışı karakter) ve Marka Taklidi (Typosquatting) analizi yapar."""
    hostname = extract_hostname(url)
    host_no_www = hostname[4:] if hostname.startswith("www.") else hostname
    parts = [p for p in host_no_www.split(".") if p]

    # Ana alan adı etiketi (ör. 'm1crosoft.com' -> 'm1crosoft', 'istanbulc.edu.tr' -> 'istanbulc')
    if len(parts) >= 3 and parts[-2] in {"co", "com", "edu", "gov", "org", "net"}:
        sld = parts[-3]
    elif len(parts) >= 2:
        sld = parts[-2]
    else:
        sld = host_no_www

    non_ascii_chars = sorted({ch for ch in hostname if ord(ch) >= 128})
    has_non_ascii = len(non_ascii_chars) > 0

    # Leetspeak ve Homograph karakterlerini normalize et (ör. m1crosoft -> microsoft, mıcrosoft -> microsoft)
    normalized_sld = sld.translate(CONFUSABLE_MAP).replace("rn", "m")
    # '1' hem 'i' hem 'l' yerine kullanılabilir (paypa1 -> paypal)
    normalized_sld_l = sld.replace("1", "l").translate(CONFUSABLE_MAP).replace("rn", "m")

    spoofed_brand: str | None = None
    spoof_reason: str | None = None

    for brand in PROTECTED_BRANDS:
        # Gerçek marka alan adıysa (ör. microsoft.com) taklit değildir
        if sld == brand and not has_non_ascii:
            spoofed_brand = None
            spoof_reason = None
            break

        # 1) Homograph veya Leetspeak ile birebir marka eşleşmesi (mıcrosoft, m1crosoft, g00gle, paypa1)
        if normalized_sld == brand or normalized_sld_l == brand:
            spoofed_brand = brand
            spoof_reason = (
                "IDN / Homograph karakter taklidi"
                if has_non_ascii
                else "Leetspeak / rakam-harf değişimi ile marka taklidi"
            )
            break

        # 2) 1 harf farkla yazım hatası taklidi (ör. microsooft.com, gooogle.com, paypall.com)
        if len(brand) >= 5 and _edit_distance(normalized_sld, brand) == 1:
            spoofed_brand = brand
            spoof_reason = "Yazım benzerliği (typosquatting) ile marka taklidi"
            break

        # 3) Marka adı başka kelimelerle birleştirilmiş sahte domain (ör. paypal-secure-login.tk)
        if brand in sld and sld != brand:
            spoofed_brand = brand
            spoof_reason = "Marka adını içeren şüpheli alan adı"
            break

    return {
        "hostname": hostname,
        "sld": sld,
        "has_non_ascii": has_non_ascii,
        "non_ascii_chars": non_ascii_chars,
        "is_brand_spoof": spoofed_brand is not None,
        "spoofed_brand": spoofed_brand,
        "spoof_reason": spoof_reason,
    }


def extract_url_features(url: str) -> dict[str, Any]:
    """Tek bir ham URL'den 19 sayısal + 1 kategorik (toplam 20) özellik sözlüğü çıkarır."""
    norm = normalize_url(url)
    lower = norm.lower()

    if "?" in norm:
        before_query, query = norm.split("?", 1)
    else:
        before_query, query = norm, ""

    if "/" in before_query:
        host_port, path = before_query.split("/", 1)
        path = "/" + path
    else:
        host_port, path = before_query, ""

    hostname = host_port.split(":", 1)[0].lower()
    host_no_www = hostname[4:] if hostname.startswith("www.") else hostname

    url_len = len(norm)
    digit_count = sum(ch.isdigit() for ch in norm)
    digit_ratio = digit_count / url_len if url_len > 0 else 0.0

    host_parts = [p for p in host_no_www.split(".") if p]
    has_ip = 1 if IP_PATTERN.match(host_no_www) else 0
    if has_ip or len(host_parts) < 2:
        subdomain_count = 0
        tld = "ip" if has_ip else "other"
        sld = host_no_www
    else:
        subdomain_count = max(0, len(host_parts) - 2)
        raw_tld = host_parts[-1]
        tld = raw_tld if raw_tld in KNOWN_TLDS else "other"
        sld = host_parts[-2]

    has_digit_in_domain = 1 if any(ch.isdigit() for ch in sld) else 0
    suspicious_word_count = sum(1 for w in SUSPICIOUS_WORDS if w in lower) + sum(
        1 for b in BRAND_KEYWORDS if b in lower and sld != b
    )
    is_shortener = 1 if host_no_www in SHORTENER_DOMAINS else 0

    return {
        "url_length": url_len,
        "hostname_length": len(hostname),
        "path_length": len(path),
        "query_length": len(query),
        "dot_count": norm.count("."),
        "hyphen_count": norm.count("-"),
        "underscore_count": norm.count("_"),
        "slash_count": norm.count("/"),
        "question_count": norm.count("?"),
        "equal_count": norm.count("="),
        "at_count": norm.count("@"),
        "digit_count": digit_count,
        "digit_ratio": round(digit_ratio, 4),
        "subdomain_count": subdomain_count,
        "has_ip": has_ip,
        "has_digit_in_domain": has_digit_in_domain,
        "suspicious_word_count": suspicious_word_count,
        "is_shortener": is_shortener,
        "url_entropy": round(shannon_entropy(norm), 4),
        "tld_group": tld,
    }


def extract_features_dataframe(urls: pd.Series | list[str]) -> pd.DataFrame:
    """URL listesi veya pandas Series için özellik DataFrame'i üretir."""
    records = [extract_url_features(u) for u in urls]
    return pd.DataFrame(records, columns=ALL_FEATURES)


def explain_url_signals(
    url: str,
    features: dict[str, Any],
    spoofing: dict[str, Any] | None = None,
    is_phishing: bool = False,
) -> list[dict[str, str]]:
    """Web arayüzünde tahminle tutarlı ve anlaşılır risk/güven sinyalleri üretir."""
    signals: list[dict[str, str]] = []
    raw = str(url).strip().lower()
    spoof = spoofing if spoofing is not None else detect_domain_spoofing(url)

    if spoof["has_non_ascii"]:
        chars_str = ", ".join(f"'{c}'" for c in spoof["non_ascii_chars"])
        signals.append(
            {
                "type": "danger",
                "title": f"IDN / Homograph Saldırısı Şüphesi ({chars_str})",
                "detail": "Alan adında ASCII dışı benzer görünümlü karakter tespit edildi. Bu teknik meşru siteleri taklit etmek için kullanılır.",
            }
        )

    if spoof["is_brand_spoof"]:
        signals.append(
            {
                "type": "danger",
                "title": f"Marka Taklidi / Typosquatting ({spoof['spoofed_brand']})",
                "detail": f"{spoof['spoof_reason']}: '{spoof['sld']}' alan adı bilinen '{spoof['spoofed_brand']}' markasını taklit ediyor olabilir.",
            }
        )

    if features["has_ip"]:
        signals.append(
            {
                "type": "danger",
                "title": "Alan Adı Yerine IP Adresi",
                "detail": "Meşru siteler nadiren doğrudan IP adresi kullanır.",
            }
        )

    if features["at_count"] > 0:
        signals.append(
            {
                "type": "danger",
                "title": "'@' Karakteri İçeriyor",
                "detail": "'@' işareti tarayıcıda gerçek hedef adresi gizlemek için kullanılabilir.",
            }
        )

    if features["has_digit_in_domain"] and not features["has_ip"]:
        signals.append(
            {
                "type": "warning",
                "title": "Alan Adında Rakam Kullanımı",
                "detail": "Ana alan adı içinde rakam geçmesi (örn. m1crosoft, paypa1) oltalama sitelerinde sık görülür.",
            }
        )

    if features["is_shortener"]:
        signals.append(
            {
                "type": "warning",
                "title": "URL Kısaltıcı Servis",
                "detail": "Kısaltılmış bağlantılar gerçek hedef adresi gizleyebilir.",
            }
        )

    if features["suspicious_word_count"] > 0:
        signals.append(
            {
                "type": "danger" if features["suspicious_word_count"] >= 2 else "warning",
                "title": f"Şüpheli Anahtar Kelimeler ({features['suspicious_word_count']} adet)",
                "detail": "URL içinde login, verify, secure, paypal gibi kimlik avı kelimeleri tespit edildi.",
            }
        )

    if features["url_length"] > 75:
        signals.append(
            {
                "type": "warning",
                "title": f"Uzun URL ({features['url_length']} karakter)",
                "detail": "75 karakterden uzun URL'ler phishing saldırılarında daha sık görülür.",
            }
        )

    if features["subdomain_count"] >= 3:
        signals.append(
            {
                "type": "warning",
                "title": f"Çoklu Alt Alan Adı ({features['subdomain_count']} subdomain)",
                "detail": "Çok sayıda alt alan adı marka taklidi işareti olabilir.",
            }
        )

    if features["hyphen_count"] >= 3:
        signals.append(
            {
                "type": "warning",
                "title": f"Fazla Tire Kullanımı ({features['hyphen_count']} adet)",
                "detail": "Phishing alan adlarında kelimeleri ayırmak için sıkça '-' kullanılır.",
            }
        )

    if raw.startswith("https://"):
        signals.append(
            {
                "type": "info",
                "title": "HTTPS Protokolü",
                "detail": "Bağlantı HTTPS kullanıyor (ancak phishing siteleri de HTTPS kullanabilir).",
            }
        )
    elif raw.startswith("http://"):
        signals.append(
            {
                "type": "warning",
                "title": "Şifresiz HTTP",
                "detail": "URL şifrelenmemiş HTTP protokolü kullanıyor.",
            }
        )

    has_risk_signal = any(s["type"] in ("danger", "warning") for s in signals)
    if is_phishing and not has_risk_signal:
        signals.insert(
            0,
            {
                "type": "danger",
                "title": "ML Modeli Yüksek Phishing Deseni Tespit Etti",
                "detail": "URL uzunluğu, karakter entropisi ve TLD/yol örüntüsü eğitim verisindeki zararlı URL'lerle yüksek benzerlik gösteriyor.",
            },
        )
    elif not is_phishing and not has_risk_signal:
        signals.append(
            {
                "type": "safe",
                "title": "Belirgin Yapısal Risk Yok",
                "detail": "URL uzunluğu, karakter dağılımı ve alan adı yapısı olağan görünüyor.",
            }
        )

    return signals
