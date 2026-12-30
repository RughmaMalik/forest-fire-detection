"""
03_train_evaluate.py
Runs the full ML evaluation for the Smart Forest Fire Detection project:
  E1: Algeria -> Algeria (5-fold CV, LR vs RF)
  E2: Algeria -> Pakistan 2021-2026 (zero-shot transfer, LR vs RF)
  E3: Algeria + Sigmoid Recalibration on Pakistan 2012-2020 -> Pakistan 2021-2026
  E4: Retrained on Pakistan 2012-2020 -> Pakistan 2021-2026 (chronological split, LR vs RF)
  E5: Retrained on Pakistan 2012-2020 + dry_season -> Pakistan 2021-2026

Saves metrics, plots for the report, and ESP32-ready Logistic Regression weights.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PLOT_DIR = BASE_DIR / "plots"
RES_DIR = BASE_DIR / "results"
PLOT_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

FEATS_4 = ["Temperature", "RH", "Ws", "Rain"]
FEATS_5 = ["Temperature", "RH", "Ws", "Rain", "dry_season"]


def make_lr(balanced=False):
    cw = "balanced" if balanced else None
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight=cw, max_iter=1000))


def make_rf(balanced=True):
    cw = "balanced" if balanced else None
    return RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=5,
        class_weight=cw, random_state=42, n_jobs=-1
    )


def eval_probs(name, y_true, probs, thresh=0.5):
    preds = (probs >= thresh).astype(int)
    return {
        "Experiment": name,
        "Threshold": round(float(thresh), 3),
        "Accuracy_%": round(float(accuracy_score(y_true, preds) * 100.0), 2),
        "Bal_Acc_%": round(float(balanced_accuracy_score(y_true, preds) * 100.0), 2),
        "ROC_AUC": round(float(roc_auc_score(y_true, probs)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, probs)), 4),
        "Brier": round(float(brier_score_loss(y_true, probs)), 4),
        "Precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "Positives": int(y_true.sum()),
        "Total": int(len(y_true)),
    }


def extract_lr_params(pipe):
    sc = pipe.named_steps["standardscaler"]
    clf = pipe.named_steps["logisticregression"]
    return {
        "mu": [round(float(v), 4) for v in sc.mean_],
        "sd": [round(float(v), 4) for v in sc.scale_],
        "w": [round(float(v), 4) for v in clf.coef_[0]],
        "b": round(float(clf.intercept_[0]), 4),
    }


def best_f1_threshold(y_true, probs):
    prec, rec, th = precision_recall_curve(y_true, probs)
    f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-9)
    idx = int(np.argmax(f1s))
    return float(th[idx])


def main():
    alg = pd.read_csv(DATA_DIR / "algeria_clean.csv")
    pk = pd.read_csv(DATA_DIR / "pakistan_full.csv")

    pk_train = pk[pk["year"] <= 2020].copy()
    pk_test = pk[pk["year"] >= 2021].copy()

    print(f"Algeria: {len(alg)} rows ({alg['y'].sum()} fire)")
    print(f"Pakistan train (2012-2020): {len(pk_train)} rows ({pk_train['y'].sum()} fire)")
    print(f"Pakistan test  (2021-2026): {len(pk_test)} rows ({pk_test['y'].sum()} fire)\n")

    results = []
    curves = {}

    # ---------------- E1: Algeria -> Algeria (5-fold CV) ----------------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for label, model in [("E1 Algeria CV - LogReg", make_lr(balanced=True)),
                         ("E1 Algeria CV - RandomForest", make_rf(balanced=True))]:
        p_cv = cross_val_predict(model, alg[FEATS_4], alg["y"], cv=cv, method="predict_proba")[:, 1]
        results.append(eval_probs(label, alg["y"].to_numpy(), p_cv, 0.5))

    # Fit on full Algeria
    alg_lr = make_lr(balanced=True).fit(alg[FEATS_4], alg["y"])
    alg_rf = make_rf(balanced=True).fit(alg[FEATS_4], alg["y"])

    # ---------------- E2: Algeria -> Pakistan (zero-shot) ----------------
    p_e2_lr_full = alg_lr.predict_proba(pk[FEATS_4])[:, 1]
    p_e2_rf_full = alg_rf.predict_proba(pk[FEATS_4])[:, 1]
    results.append(eval_probs("E2 Algeria->PK (All 2012-26) - LogReg", pk["y"].to_numpy(), p_e2_lr_full, 0.5))
    results.append(eval_probs("E2 Algeria->PK (All 2012-26) - RF", pk["y"].to_numpy(), p_e2_rf_full, 0.5))

    p_e2_lr = alg_lr.predict_proba(pk_test[FEATS_4])[:, 1]
    p_e2_rf = alg_rf.predict_proba(pk_test[FEATS_4])[:, 1]
    results.append(eval_probs("E2 Algeria->PK (2021-26) - LogReg", pk_test["y"].to_numpy(), p_e2_lr, 0.5))
    results.append(eval_probs("E2 Algeria->PK (2021-26) - RF", pk_test["y"].to_numpy(), p_e2_rf, 0.5))
    curves["E2 Algeria->PK (LogReg)"] = p_e2_lr
    curves["E2 Algeria->PK (RF)"] = p_e2_rf

    # ---------------- E3: Algeria + Platt Recalibration on PK 2012-2020 ----------------
    # Fit 1D logistic regression on Algeria LR logit: z_cal = a * z_alg + c
    # Still folds cleanly into the exact 4-weight ESP32 formula!
    z_alg_tr = alg_lr.decision_function(pk_train[FEATS_4]).reshape(-1, 1)
    z_alg_te = alg_lr.decision_function(pk_test[FEATS_4]).reshape(-1, 1)
    cal = LogisticRegression(class_weight=None).fit(z_alg_tr, pk_train["y"])
    p_e3_lr = cal.predict_proba(z_alg_te)[:, 1]
    th_e3 = best_f1_threshold(pk_train["y"].to_numpy(), cal.predict_proba(z_alg_tr)[:, 1])
    results.append(eval_probs("E3 Algeria+Recalibrated->PK (2021-26) - LogReg", pk_test["y"].to_numpy(), p_e3_lr, th_e3))
    curves["E3 Recalibrated Alg (LogReg)"] = p_e3_lr

    # Fold Platt calibration into ESP32 weights
    alg_p = extract_lr_params(alg_lr)
    a_cal = float(cal.coef_[0][0])
    c_cal = float(cal.intercept_[0])
    recal_params = {
        "mu": alg_p["mu"],
        "sd": alg_p["sd"],
        "w": [round(a_cal * wi, 4) for wi in alg_p["w"]],
        "b": round(a_cal * alg_p["b"] + c_cal, 4),
    }

    # ---------------- E4: Retrained on Pakistan 2012-2020 -> 2021-2026 ----------------
    # Balanced (for high recall / risk score) and Unbalanced (for true calibrated probability)
    pk_lr_bal = make_lr(balanced=True).fit(pk_train[FEATS_4], pk_train["y"])
    pk_lr_cal = make_lr(balanced=False).fit(pk_train[FEATS_4], pk_train["y"])
    pk_rf = make_rf(balanced=True).fit(pk_train[FEATS_4], pk_train["y"])

    p_e4_lr_bal = pk_lr_bal.predict_proba(pk_test[FEATS_4])[:, 1]
    p_e4_lr_cal = pk_lr_cal.predict_proba(pk_test[FEATS_4])[:, 1]
    p_e4_rf = pk_rf.predict_proba(pk_test[FEATS_4])[:, 1]

    th_e4_cal = best_f1_threshold(pk_train["y"].to_numpy(), pk_lr_cal.predict_proba(pk_train[FEATS_4])[:, 1])
    results.append(eval_probs("E4 Retrained PK (2021-26) - LogReg (balanced)", pk_test["y"].to_numpy(), p_e4_lr_bal, 0.5))
    results.append(eval_probs("E4 Retrained PK (2021-26) - LogReg (calibrated)", pk_test["y"].to_numpy(), p_e4_lr_cal, th_e4_cal))
    results.append(eval_probs("E4 Retrained PK (2021-26) - RF", pk_test["y"].to_numpy(), p_e4_rf, 0.5))
    curves["E4 Retrained PK (LogReg)"] = p_e4_lr_bal
    curves["E4 Retrained PK (RF)"] = p_e4_rf

    # ---------------- E5: Retrained on Pakistan + dry_season ----------------
    pk_lr_dry = make_lr(balanced=True).fit(pk_train[FEATS_5], pk_train["y"])
    pk_rf_dry = make_rf(balanced=True).fit(pk_train[FEATS_5], pk_train["y"])
    p_e5_lr = pk_lr_dry.predict_proba(pk_test[FEATS_5])[:, 1]
    p_e5_rf = pk_rf_dry.predict_proba(pk_test[FEATS_5])[:, 1]
    results.append(eval_probs("E5 Retrained PK + DrySeason - LogReg", pk_test["y"].to_numpy(), p_e5_lr, 0.5))
    results.append(eval_probs("E5 Retrained PK + DrySeason - RF", pk_test["y"].to_numpy(), p_e5_rf, 0.5))
    curves["E5 PK+DrySeason (LogReg)"] = p_e5_lr

    # Save metrics table
    res_df = pd.DataFrame(results)
    res_df.to_csv(RES_DIR / "metrics_summary.csv", index=False)
    print(res_df.to_string(index=False))

    # Also refit the final deployment LR on ALL Pakistan data (2012-2026) with balanced weights
    # (so its probability spans 0..1 cleanly as a weather risk index for the ESP32 0-100 score!)
    deploy_lr = make_lr(balanced=True).fit(pk[FEATS_4], pk["y"])
    weights_out = {
        "features": FEATS_4,
        "algeria_lr": alg_p,
        "recalibrated_algeria_lr": recal_params,
        "pakistan_2012_2020_lr_balanced": extract_lr_params(pk_lr_bal),
        "pakistan_full_deploy_lr_balanced": extract_lr_params(deploy_lr),
    }
    (RES_DIR / "lr_weights.json").write_text(json.dumps(weights_out, indent=2), encoding="utf-8")

    # ---------------- PLOTS ----------------
    y_te = pk_test["y"].to_numpy()

    # 1. ROC & PR curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for label, probs in curves.items():
        fpr, tpr, _ = roc_curve(y_te, probs)
        auc = roc_auc_score(y_te, probs)
        ax1.plot(fpr, tpr, lw=2, label=f"{label} (AUC={auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_te, probs)
        ap = average_precision_score(y_te, probs)
        ax2.plot(rec, prec, lw=2, label=f"{label} (AP={ap:.3f})")

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.set_title("ROC Curves on Pakistan Test Set (2021-2026)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    base_rate = y_te.mean()
    ax2.axhline(base_rate, color="k", ls="--", alpha=0.4, label=f"Baseline ({base_rate:.3f})")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curves (Pakistan 2021-2026)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "roc_pr_curves.png", dpi=180)
    plt.close()

    # 2. Calibration curve (Zero-shot Algeria vs Recalibrated vs Retrained Calibrated)
    fig, ax = plt.subplots(figsize=(6.2, 5))
    for label, probs in [
        ("E2 Algeria->PK (uncalibrated)", p_e2_lr),
        ("E3 Algeria + Platt recalibrated", p_e3_lr),
        ("E4 Retrained PK (calibrated)", p_e4_lr_cal),
    ]:
        frac_pos, mean_pred = calibration_curve(y_te, probs, n_bins=8, strategy="quantile")
        ax.plot(mean_pred, frac_pos, "o-", lw=2, label=f"{label} (Brier={brier_score_loss(y_te, probs):.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect calibration")
    ax.set_xlabel("Predicted fire probability")
    ax.set_ylabel("Observed fire frequency")
    ax.set_title("Probability Calibration on Pakistan (2021-2026)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "calibration_curve.png", dpi=180)
    plt.close()

    # 3. Feature weights / importance comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x = np.arange(len(FEATS_4))
    w = 0.35
    ax1.bar(x - w / 2, alg_lr.named_steps["logisticregression"].coef_[0], w, label="Algeria LR", color="#1b9e77")
    ax1.bar(x + w / 2, pk_lr_bal.named_steps["logisticregression"].coef_[0], w, label="Pakistan LR", color="#d95f02")
    ax1.axhline(0, color="k", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(FEATS_4)
    ax1.set_ylabel("Standardized LR Coefficient")
    ax1.set_title("Logistic Regression Weights (Algeria vs Pakistan)")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x - w / 2, alg_rf.feature_importances_, w, label="Algeria RF", color="#1b9e77")
    ax2.bar(x + w / 2, pk_rf.feature_importances_, w, label="Pakistan RF", color="#d95f02")
    ax2.set_xticks(x)
    ax2.set_xticklabels(FEATS_4)
    ax2.set_ylabel("Gini Feature Importance")
    ax2.set_title("Random Forest Feature Importance")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "feature_importance.png", dpi=180)
    plt.close()

    # 4. Confusion matrices (E2 vs E4 balanced LR on 2021-2026)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    ConfusionMatrixDisplay(confusion_matrix(y_te, (p_e2_lr >= 0.5).astype(int)),
                           display_labels=["No Fire", "Fire"]).plot(ax=ax1, cmap="Blues", colorbar=False)
    ax1.set_title("E2: Algeria LR -> Pakistan (2021-26)")
    ConfusionMatrixDisplay(confusion_matrix(y_te, (p_e4_lr_bal >= 0.5).astype(int)),
                           display_labels=["No Fire", "Fire"]).plot(ax=ax2, cmap="Oranges", colorbar=False)
    ax2.set_title("E4: Retrained PK LR -> Pakistan (2021-26)")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "confusion_matrices.png", dpi=180)
    plt.close()

    # 5. Accuracy & Metrics Matrix heatmap across all experiments
    mat_df = res_df.set_index("Experiment")[["Accuracy_%", "Bal_Acc_%"]].copy()
    mat_df["ROC_AUC_%"] = (res_df.set_index("Experiment")["ROC_AUC"] * 100.0).round(2)
    mat_df["Recall_%"] = (res_df.set_index("Experiment")["Recall"] * 100.0).round(2)
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    vals = mat_df.to_numpy()
    im = ax.imshow(vals, cmap="YlGn", aspect="auto", vmin=30, vmax=100)
    ax.set_xticks(np.arange(len(mat_df.columns)))
    ax.set_xticklabels(["Accuracy (%)", "Balanced Acc (%)", "ROC-AUC (%)", "Recall (%)"], fontsize=10, fontweight="bold")
    ax.set_yticks(np.arange(len(mat_df.index)))
    ax.set_yticklabels(mat_df.index, fontsize=8.5)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center",
                    color="white" if v > 78 else "#0F172A", fontsize=9, fontweight="bold")
    ax.set_title("Model Accuracy & Evaluation Matrix Across All Experiments (E1-E5)", fontsize=11.5, fontweight="bold", pad=12)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="%")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "accuracy_matrix.png", dpi=180)
    plt.close()

    print("\n--- ESP32 Deployment Weights (Pakistan-retrained balanced LR) ---")
    dp = weights_out["pakistan_full_deploy_lr_balanced"]
    print(f"const float ML_MU[4] = {{{', '.join(f'{v:.4f}' for v in dp['mu'])}}};")
    print(f"const float ML_SD[4] = {{{', '.join(f'{v:.4f}' for v in dp['sd'])}}};")
    print(f"const float ML_W[4]  = {{{', '.join(f'{v:.4f}' for v in dp['w'])}}};")
    print(f"const float ML_B     = {dp['b']:.4f};")


if __name__ == "__main__":
    main()
