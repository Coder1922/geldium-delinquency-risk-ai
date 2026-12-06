"""Cross-validation, threshold analysis, and subgroup fairness auditing."""

import argparse
from pathlib import Path
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.model import build_geldium_logreg_pipeline


def compute_group_fairness(df_eval: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Computes selection rate, FPR, precision, recall, and Disparate Impact Ratio."""
    rows = []
    for grp, sub in df_eval.groupby(group_col, observed=False):
        tp = ((sub["Delinquent_Account"] == 1) & (sub["Pred"] == 1)).sum()
        fp = ((sub["Delinquent_Account"] == 0) & (sub["Pred"] == 1)).sum()
        fn = ((sub["Delinquent_Account"] == 1) & (sub["Pred"] == 0)).sum()
        tn = ((sub["Delinquent_Account"] == 0) & (sub["Pred"] == 0)).sum()

        actual_rate = sub["Delinquent_Account"].mean()
        sel_rate = sub["Pred"].mean()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        rows.append(
            {
                "Group": grp,
                "N": len(sub),
                "Actual_Delinq_Rate": actual_rate,
                "Selection_Rate": sel_rate,
                "Precision": prec,
                "Recall": rec,
                "FPR": fpr,
            }
        )
    res = pd.DataFrame(rows)
    max_sel = res["Selection_Rate"].max()
    res["Disparate_Impact_Ratio"] = res["Selection_Rate"] / max_sel if max_sel > 0 else 0.0
    return res


def run_evaluation(data_path: str, threshold: float = 0.50):
    df = pd.read_excel(data_path)
    X = df.drop(columns=["Delinquent_Account"])
    y = df["Delinquent_Account"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipeline = build_geldium_logreg_pipeline(
        include_sensitive_features=False,
        include_card_type=False,
        C=0.5,
        penalty="l2",
    )

    y_prob = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    print(f"=== Out-of-Fold Classification Report (Threshold = {threshold:.2f}) ===")
    print(classification_report(y, y_pred, digits=3))
    print("Confusion Matrix:
", confusion_matrix(y, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y, y_prob):.3f}")
    print(f"PR-AUC : {average_precision_score(y, y_prob):.3f}")

    # Subgroup Fairness Audit
    eval_df = df.copy()
    eval_df["Pred"] = y_pred
    eval_df["Age_Bracket"] = pd.cut(
        eval_df["Age"],
        bins=[17, 30, 50, 100],
        labels=["Young (18-30)", "Mid (31-50)", "Senior (51+)"],
    )
    emp_map = {
        "EMP": "Employed",
        "employed": "Employed",
        "Employed": "Employed",
        "Self-employed": "Self-Employed",
        "Unemployed": "Unemployed",
        "retired": "Retired",
    }
    eval_df["Employment_Clean"] = eval_df["Employment_Status"].map(emp_map)

    for col in ["Age_Bracket", "Location", "Credit_Card_Type", "Employment_Clean"]:
        print(f"
=== Fairness Audit: {col} ===")
        print(
            compute_group_fairness(eval_df, col).to_string(
                index=False, float_format=lambda x: f"{x:.3f}"
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Geldium Delinquency Model")
    parser.add_argument(
        "--data",
        type=str,
        default="data/raw/Delinquency_prediction_dataset.xlsx",
        help="Path to Excel dataset",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Decision threshold for flagging high risk",
    )
    args = parser.parse_args()
    run_evaluation(args.data, threshold=args.threshold)
