"""Domain-specific feature engineering and anomaly handling for Geldium credit data."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class GeldiumFeatureEngineer(BaseEstimator, TransformerMixin):
    """Cleans Geldium EDA anomalies and engineers behavioral risk features."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # 1. Drop non-predictive customer identifier if present
        if "Customer_ID" in df.columns:
            df = df.drop(columns=["Customer_ID"])

        # 2. Standardize inconsistent Employment_Status encoding
        emp_map = {
            "EMP": "Employed",
            "employed": "Employed",
            "Employed": "Employed",
            "Self-employed": "Self-Employed",
            "Unemployed": "Unemployed",
            "retired": "Retired",
        }
        if "Employment_Status" in df.columns:
            df["Employment_Status"] = (
                df["Employment_Status"].map(emp_map).fillna("Unknown")
            )

        # 3. Flag and cap Credit_Utilization > 1.0 (over-limit anomalies)
        df["Over_Limit_Flag"] = (df["Credit_Utilization"] > 1.0).astype(int)
        df["Credit_Utilization"] = df["Credit_Utilization"].clip(upper=1.0)

        # 4. Flag clipping floor artifacts (0.05 utilization, 0.10 DTI) & zero tenure
        df["Util_Floor_Flag"] = np.isclose(df["Credit_Utilization"], 0.05).astype(int)
        df["DTI_Floor_Flag"] = np.isclose(df["Debt_to_Income_Ratio"], 0.10).astype(int)
        df["New_Account_Flag"] = (df["Account_Tenure"] == 0).astype(int)

        # 5. Ordinal-encode Month_1 to Month_6 payment trajectory (On-time=0, Late=1, Missed=2)
        month_cols = [f"Month_{i}" for i in range(1, 7) if f"Month_{i}" in df.columns]
        pay_map = {"On-time": 0, "Late": 1, "Missed": 2}
        for col in month_cols:
            df[col] = df[col].map(pay_map).fillna(0)

        # Behavioral trajectory aggregations
        df["Total_Missed_6M"] = (df[month_cols] == 2).sum(axis=1)
        df["Total_Late_6M"] = (df[month_cols] == 1).sum(axis=1)
        weights = np.array([1, 1, 2, 2, 3, 3])[: len(month_cols)]
        df["Weighted_Payment_Stress"] = df[month_cols].values.dot(weights)

        # 6. Non-linear interaction term (captures prime-score / high-utilization defaults)
        df["Util_x_Missed"] = df["Credit_Utilization"] * df["Missed_Payments"]

        return df
