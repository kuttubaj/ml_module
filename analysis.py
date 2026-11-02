"""Hotel booking cancellation project.

Run:  python analysis.py

The script creates results/ with metrics, a threshold analysis and figures.  It
does not use information that becomes available after the booking was made.
"""
from pathlib import Path
import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
RANDOM_STATE = 42
DATA = Path("hotel_bookings.csv")
OUT = Path("results")
OUT.mkdir(exist_ok=True)

# Information that is observed after the reservation decision / can reveal the target.
LEAKAGE_COLUMNS = [
    "reservation_status",          # status directly says whether the booking was cancelled
    "reservation_status_date",     # date of the final status
    "assigned_room_type",          # final allocated room can change after booking
    "booking_changes",             # number of later changes is not known at booking creation
    "company",                     # 94% missing; removing follows the baseline brief and avoids an unstable ID field
]
TARGET = "is_canceled"


def business_cost(y_true, y_pred, fp_cost=10, fn_cost=1):
    """Cost for overbooking: predicting cancellation for a guest who arrives is worst."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return fp_cost * fp + fn_cost * fn, {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def find_threshold(y_true, probabilities, fp_cost=10, fn_cost=1):
    rows = []
    for threshold in np.arange(0.05, 0.96, 0.01):
        pred = (probabilities >= threshold).astype(int)
        cost, cells = business_cost(y_true, pred, fp_cost, fn_cost)
        rows.append({"threshold": round(float(threshold), 2), "business_cost": cost, **cells,
                     "precision": precision_score(y_true, pred, zero_division=0),
                     "recall": recall_score(y_true, pred, zero_division=0)})
    table = pd.DataFrame(rows)
    best = table.loc[table.business_cost.idxmin()]
    return float(best.threshold), table, best.to_dict()


def build_models(numeric, categorical):
    logistic_prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    tree_prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), categorical),
    ])
    return {
        "Logistic Regression": Pipeline([
            ("preprocess", logistic_prep),
            ("model", LogisticRegression(max_iter=1200, class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "Gradient Boosting": Pipeline([
            ("preprocess", tree_prep),
            ("model", HistGradientBoostingClassifier(max_iter=180, learning_rate=0.08,
                                                       max_leaf_nodes=31, l2_regularization=0.5,
                                                       random_state=RANDOM_STATE)),
        ]),
    }


def main():
    df = pd.read_csv(DATA, na_values=["NULL", "null"])
    initial_rows = len(df)
    duplicate_rows = int(df.duplicated().sum())
    # Exact duplicate reservations add no information and make evaluation optimistic.
    df = df.drop_duplicates().copy()
    df = df.drop(columns=LEAKAGE_COLUMNS)
    # Values specified in the assignment.  The transformers below are fitted only
    # on training folds for every other missing field.
    df["children"] = df["children"].fillna(0)
    df["agent"] = df["agent"].fillna(0)

    X = df.drop(columns=TARGET)
    y = df[TARGET].astype(int)
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models(numeric, categorical)
    comparison = []
    oof_predictions = {}
    for name, pipeline in models.items():
        prob = cross_val_predict(clone(pipeline), X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        threshold, _, threshold_info = find_threshold(y_train.to_numpy(), prob)
        pred = (prob >= threshold).astype(int)
        comparison.append({
            "model": name,
            "cv_roc_auc": roc_auc_score(y_train, prob),
            "cv_pr_auc": average_precision_score(y_train, prob),
            "chosen_threshold": threshold,
            "cv_business_cost": threshold_info["business_cost"],
            "cv_false_positive": threshold_info["fp"],
            "cv_false_negative": threshold_info["fn"],
            "cv_precision": precision_score(y_train, pred, zero_division=0),
            "cv_recall": recall_score(y_train, pred, zero_division=0),
        })
        oof_predictions[name] = prob
        print(f"Completed 5-fold CV: {name}")

    comparison_df = pd.DataFrame(comparison).sort_values("cv_business_cost").reset_index(drop=True)
    best_name = comparison_df.loc[0, "model"]
    threshold = float(comparison_df.loc[0, "chosen_threshold"])
    best_model = models[best_name].fit(X_train, y_train)
    test_prob = best_model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= threshold).astype(int)
    test_cost, cells = business_cost(y_test, test_pred)
    test_metrics = {
        "selected_model": best_name,
        "threshold": threshold,
        "test_roc_auc": roc_auc_score(y_test, test_prob),
        "test_pr_auc": average_precision_score(y_test, test_prob),
        "test_precision": precision_score(y_test, test_pred, zero_division=0),
        "test_recall": recall_score(y_test, test_pred, zero_division=0),
        "test_business_cost": test_cost,
        "cost_definition": "10 × false positives + 1 × false negatives",
        **cells,
    }
    comparison_df.to_csv(OUT / "model_comparison.csv", index=False)
    with open(OUT / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, ensure_ascii=False, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value))
    audit = {
        "original_rows": initial_rows,
        "rows_after_exact_duplicate_removal": len(df),
        "exact_duplicates_removed": duplicate_rows,
        "target_cancellation_rate": float(y.mean()),
        "missing_values_after_read": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "dropped_as_leakage_or_post_booking": LEAKAGE_COLUMNS,
        "split": "80/20 stratified holdout; 5-fold StratifiedKFold on training data",
    }
    with open(OUT / "data_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value))

    _, curve, _ = find_threshold(y_train.to_numpy(), oof_predictions[best_name])
    curve.to_csv(OUT / "threshold_curve.csv", index=False)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(curve["threshold"], curve["business_cost"], color="#1f4e79", linewidth=2.5)
    ax.axvline(threshold, color="#c00000", linestyle="--", label=f"chosen threshold = {threshold:.2f}")
    ax.set(xlabel="Cancellation probability threshold", ylabel="Validation business cost", title="Threshold chosen for asymmetric overbooking risk")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "threshold_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    labels = ["Stayed", "Cancelled"]
    counts = y.value_counts().sort_index()
    ax.bar(labels, counts.values, color=["#4f81bd", "#c0504d"])
    for i, value in enumerate(counts.values):
        ax.text(i, value + 1200, f"{value:,}", ha="center", fontweight="bold")
    ax.set(title="Class balance after duplicate removal", ylabel="Bookings")
    fig.tight_layout()
    fig.savefig(OUT / "class_balance.png", dpi=160)
    plt.close(fig)
    print("\nSelected model and holdout metrics")
    print(json.dumps(test_metrics, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value)))


if __name__ == "__main__":
    main()
