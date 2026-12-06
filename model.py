"""Leak-free Scikit-Learn pipeline builder for Geldium delinquency prediction."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import GeldiumFeatureEngineer


def build_geldium_logreg_pipeline(
    include_sensitive_features: bool = False,
    include_card_type: bool = False,
    C: float = 0.5,
    penalty: str = "l2",
) -> Pipeline:
    """Builds a Regularized Logistic Regression pipeline with fairness controls.

    Args:
        include_sensitive_features: Whether to include Age and Location (default False for fairness).
        include_card_type: Whether to include Credit_Card_Type (default False to mitigate Student card proxy bias).
        C: Inverse regularization strength.
        penalty: Regularization norm ('l1' or 'l2').
    """
    num_features = [
        "Income",
        "Credit_Score",
        "Credit_Utilization",
        "Missed_Payments",
        "Loan_Balance",
        "Debt_to_Income_Ratio",
        "Account_Tenure",
        "Total_Missed_6M",
        "Total_Late_6M",
        "Weighted_Payment_Stress",
        "Util_x_Missed",
    ]
    if include_sensitive_features:
        num_features.append("Age")

    flag_features = [
        "Over_Limit_Flag",
        "Util_Floor_Flag",
        "DTI_Floor_Flag",
        "New_Account_Flag",
    ]

    cat_features = ["Employment_Status"]
    if include_card_type:
        cat_features.append("Credit_Card_Type")
    if include_sensitive_features:
        cat_features.append("Location")

    num_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )

    cat_transformer = Pipeline(
        steps=[("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"))]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_features),
            ("flags", "passthrough", flag_features),
            ("cat", cat_transformer, cat_features),
        ],
        remainder="drop",
    )

    classifier = LogisticRegression(
        penalty=penalty,
        C=C,
        class_weight="balanced",
        solver="liblinear",
        max_iter=1000,
        random_state=42,
    )

    return Pipeline(
        steps=[
            ("feature_eng", GeldiumFeatureEngineer()),
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
