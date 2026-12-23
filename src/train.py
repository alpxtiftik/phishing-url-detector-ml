"""Phishing URL Tespiti — Uçtan Uca Eğitim, Optimizasyon ve Değerlendirme Hattı.

Çalıştırma:
    .venv/bin/python -m src.train
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    extract_features_dataframe,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "phishing_site_urls.csv"
MODELS_DIR = PROJECT_ROOT / "models"


def is_clean_url(url: str) -> bool:
    """Yazdırılabilir ASCII karakterlerden oluşan ve geçerli yapıdaki URL'leri doğrular."""
    if not isinstance(url, str):
        return False
    u = url.strip()
    if len(u) < 4 or "." not in u:
        return False
    return all(32 < ord(ch) < 127 for ch in u)


def load_and_clean_data(csv_path: Path, sample_size: int, random_state: int) -> tuple[pd.DataFrame, dict]:
    """Veri setini yükler, temizler ve istatistiklerini döndürür."""
    raw_df = pd.read_csv(csv_path)
    raw_rows = len(raw_df)
    null_rows = int(raw_df.isna().any(axis=1).sum())

    df = raw_df.dropna(subset=["URL", "Label"]).copy()
    df["URL"] = df["URL"].astype(str).str.strip()
    df["Label"] = df["Label"].astype(str).str.strip().str.lower()
    df = df[df["Label"].isin(["good", "bad"])]

    # Tekrar eden URL'leri kaldır (Train/Test arası veri sızıntısını önlemek için kritik)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["URL"]).reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    # Bozuk / kontrol karakteri içeren veya geçersiz satırları temizle
    before_clean = len(df)
    df = df[df["URL"].map(is_clean_url)].reset_index(drop=True)
    corrupted_removed = before_clean - len(df)

    cleaned_rows = len(df)
    good_total = int((df["Label"] == "good").sum())
    bad_total = int((df["Label"] == "bad").sum())

    # Hızlı ve dengeli (stratified) örnekleme
    if sample_size > 0 and sample_size < len(df):
        df, _ = train_test_split(
            df,
            train_size=sample_size,
            stratify=df["Label"],
            random_state=random_state,
        )
        df = df.reset_index(drop=True)

    # Label Encoding: good -> 0 (Güvenli), bad -> 1 (Phishing)
    df["target"] = (df["Label"] == "bad").astype(int)

    stats = {
        "raw_rows": raw_rows,
        "null_rows": null_rows,
        "duplicates_removed": duplicates_removed,
        "corrupted_removed": corrupted_removed,
        "cleaned_total_rows": cleaned_rows,
        "cleaned_good_count": good_total,
        "cleaned_bad_count": bad_total,
        "used_sample_rows": len(df),
        "used_good_count": int((df["target"] == 0).sum()),
        "used_bad_count": int((df["target"] == 1).sum()),
        "phishing_ratio_pct": round(float(df["target"].mean() * 100), 2),
    }
    return df, stats


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Ön işleme hattı oluşturur (sayısal ölçeklendirme + kategorik One-Hot Encoding)."""
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUMERIC_FEATURES),
            ("cat", cat_transformer, CATEGORICAL_FEATURES),
        ]
    )


def plot_roc_curves(roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]], out_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        plt.plot(fpr, tpr, linewidth=2.2, label=f"{name} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Rastgele Tahmin (AUC = 0.50)")
    plt.title("Modellerin ROC Eğrisi Karşılaştırması", fontsize=13, fontweight="bold")
    plt.xlabel("False Positive Rate (Yanlış Pozitif Oranı)")
    plt.ylabel("True Positive Rate (Doğru Pozitif Oranı / Recall)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_confusion_matrices(cm_data: dict[str, np.ndarray], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (name, cm) in zip(axes.ravel(), cm_data.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Güvenli (0)", "Phishing (1)"],
            yticklabels=["Güvenli (0)", "Phishing (1)"],
        )
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Tahmin Edilen")
        ax.set_ylabel("Gerçek Değer")
    fig.suptitle("Modellerin Karışıklık Matrisi (Confusion Matrix)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_model_comparison(results: list[dict], out_path: Path) -> None:
    metrics_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels_tr = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    x = np.arange(len(results))
    width = 0.15

    plt.figure(figsize=(11, 6))
    for i, (key, label) in enumerate(zip(metrics_keys, labels_tr)):
        vals = [r[key] for r in results]
        plt.bar(x + (i - 2) * width, vals, width, label=label)

    plt.xticks(x, [r["name"] for r in results], fontsize=10)
    plt.ylim(0.5, 1.02)
    plt.ylabel("Skor")
    plt.title("Model Performans Metrikleri Karşılaştırması (Test Seti)", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", ncol=3)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_feature_importance(best_pipeline: Pipeline, model_name: str, out_path: Path) -> list[dict]:
    """En iyi ağaç tabanlı modelin en önemli 15 özelliğini çizer ve listesini döndürür."""
    clf = best_pipeline.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return []

    pre = best_pipeline.named_steps["preprocessor"]
    cat_encoder = pre.named_transformers_["cat"]
    cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    feature_names = NUMERIC_FEATURES + cat_names
    importances = clf.feature_importances_

    imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(15)
    )

    plt.figure(figsize=(9, 6))
    sns.barplot(data=imp_df, x="importance", y="feature", hue="feature", legend=False, palette="viridis")
    plt.title(f"En Önemli 15 Özellik ({model_name})", fontsize=13, fontweight="bold")
    plt.xlabel("Önem Skoru (Feature Importance)")
    plt.ylabel("Özellik")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    return [
        {"feature": row["feature"], "importance": round(float(row["importance"]), 4)}
        for _, row in imp_df.iterrows()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Phishing URL ML eğitim hattı")
    parser.add_argument("--sample-size", type=int, default=60000, help="Stratified örneklem boyutu")
    parser.add_argument("--cv-folds", type=int, default=5, help="Stratified K-Fold sayısı")
    parser.add_argument("--random-state", type=int, default=42, help="Rastgelelik tohumu")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Veri seti yükleniyor ve temizleniyor...")
    df, dataset_stats = load_and_clean_data(DATA_PATH, args.sample_size, args.random_state)
    print(f"      Ham satır: {dataset_stats['raw_rows']:,} | Temiz benzersiz: {dataset_stats['cleaned_total_rows']:,}")
    print(
        f"      Kullanılan örneklem: {dataset_stats['used_sample_rows']:,} "
        f"(Güvenli: {dataset_stats['used_good_count']:,}, Phishing: {dataset_stats['used_bad_count']:,} "
        f"[%{dataset_stats['phishing_ratio_pct']}])"
    )

    print("[2/4] URL özellikleri çıkarılıyor...")
    t0 = time.perf_counter()
    X = extract_features_dataframe(df["URL"])
    y = df["target"].values
    print(f"      {X.shape[1]} özellik {time.perf_counter() - t0:.2f} sn içinde çıkarıldı.")

    # VERİ SIZINTISINI ÖNLEME: Split işlemi scaling ve encoding'den ÖNCE yapılır!
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=args.random_state
    )
    dataset_stats["train_rows"] = int(len(X_train))
    dataset_stats["test_rows"] = int(len(X_test))

    # XGBoost dengesiz sınıf ağırlığı (negatif / pozitif oranı)
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = round(n_neg / max(n_pos, 1), 3)

    cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.random_state)

    # 4 Farklı Algoritma + Hiperparametre Optimizasyonu (GridSearchCV & RandomizedSearchCV)
    model_specs = [
        {
            "name": "Logistic Regression",
            "family": "Doğrusal Model (Scaling Gerekli)",
            "search_type": "GridSearchCV",
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=True)),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=args.random_state,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__C": [0.1, 1.0, 10.0],
            },
        },
        {
            "name": "K-Nearest Neighbors (KNN)",
            "family": "Mesafe Tabanlı (Scaling Gerekli)",
            "search_type": "GridSearchCV",
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=True)),
                    ("clf", KNeighborsClassifier(n_jobs=-1)),
                ]
            ),
            "param_grid": {
                "clf__n_neighbors": [5, 11, 21],
                "clf__weights": ["uniform", "distance"],
            },
        },
        {
            "name": "Random Forest",
            "family": "Bagging / Ağaç Tabanlı (Scaling Gereksiz)",
            "search_type": "RandomizedSearchCV",
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "clf",
                        RandomForestClassifier(
                            class_weight="balanced",
                            random_state=args.random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__n_estimators": [120, 200],
                "clf__max_depth": [15, 25, None],
                "clf__min_samples_split": [2, 5, 10],
            },
            "n_iter": 8,
        },
        {
            "name": "XGBoost",
            "family": "Boosting / Ağaç Tabanlı (Scaling Gereksiz)",
            "search_type": "RandomizedSearchCV",
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "clf",
                        XGBClassifier(
                            scale_pos_weight=scale_pos_weight,
                            eval_metric="logloss",
                            random_state=args.random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__n_estimators": [150, 250, 350],
                "clf__max_depth": [4, 6, 8],
                "clf__learning_rate": [0.05, 0.1, 0.2],
                "clf__subsample": [0.8, 1.0],
            },
            "n_iter": 10,
        },
    ]

    print(f"[3/4] 4 model {args.cv_folds}-katlı Stratified K-Fold CV ile eğitiliyor ve optimize ediliyor...")
    results: list[dict] = []
    trained_models: dict[str, Pipeline] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    cm_data: dict[str, np.ndarray] = {}

    for spec in model_specs:
        name = spec["name"]
        start = time.perf_counter()
        if spec["search_type"] == "GridSearchCV":
            search = GridSearchCV(
                estimator=spec["pipeline"],
                param_grid=spec["param_grid"],
                cv=cv,
                scoring="f1",
                n_jobs=-1,
                refit=True,
            )
        else:
            search = RandomizedSearchCV(
                estimator=spec["pipeline"],
                param_distributions=spec["param_grid"],
                n_iter=spec["n_iter"],
                cv=cv,
                scoring="f1",
                n_jobs=-1,
                random_state=args.random_state,
                refit=True,
            )

        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        best_est: Pipeline = search.best_estimator_
        trained_models[name] = best_est

        y_pred = best_est.predict(X_test)
        y_proba = best_est.predict_proba(X_test)[:, 1]

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred))
        rec = float(recall_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred))
        auc = float(roc_auc_score(y_test, y_proba))
        cm = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_proba)

        roc_data[name] = (fpr, tpr, auc)
        cm_data[name] = cm

        clean_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
        results.append(
            {
                "name": name,
                "family": spec["family"],
                "search_type": spec["search_type"],
                "cv_best_f1": round(float(search.best_score_), 4),
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "roc_auc": round(auc, 4),
                "confusion_matrix": cm.tolist(),
                "best_params": clean_params,
                "train_time_sec": round(elapsed, 2),
            }
        )
        print(
            f"      {name:<26} | Acc: {acc:.4f} | Prec: {prec:.4f} | "
            f"Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f} | Süre: {elapsed:.1f}s"
        )

    # En iyi modeli F1-Score ve ROC-AUC'ye göre seç
    results_sorted = sorted(results, key=lambda r: (r["f1"], r["roc_auc"]), reverse=True)
    best_result = results_sorted[0]
    best_model_name = best_result["name"]
    best_pipeline = trained_models[best_model_name]

    print(f"\n[4/4] En iyi model seçildi: {best_model_name} (F1={best_result['f1']}, AUC={best_result['roc_auc']})")
    joblib.dump(best_pipeline, MODELS_DIR / "best_model.joblib", compress=3)

    plot_roc_curves(roc_data, MODELS_DIR / "roc_curves.png")
    plot_confusion_matrices(cm_data, MODELS_DIR / "confusion_matrices.png")
    plot_model_comparison(results, MODELS_DIR / "model_comparison.png")
    top_features = plot_feature_importance(best_pipeline, best_model_name, MODELS_DIR / "feature_importance.png")

    summary = {
        "best_model": best_model_name,
        "dataset_stats": dataset_stats,
        "cv_folds": args.cv_folds,
        "scale_pos_weight": scale_pos_weight,
        "models": results,
        "top_features": top_features,
    }
    (MODELS_DIR / "model_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"      Model ve grafikler '{MODELS_DIR}' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
