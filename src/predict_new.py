
import pandas as pd
import numpy as np
import joblib
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

saved = joblib.load(BASE_DIR / "models" / "customer_churn_model.pkl")

model = saved["model"]
threshold = saved["threshold"]


def add_features(data):
    data = data.copy()

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    )

    data["tenure_group"] = pd.cut(
        data["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"]
    )

    data["avg_monthly_spend"] = (
        data["TotalCharges"] /
        data["tenure"].replace(0, np.nan)
    )

    service_columns = [
        "PhoneService", "MultipleLines", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies"
    ]

    data["service_count"] = (
        data[service_columns] == "Yes"
    ).sum(axis=1)

    data["has_family"] = (
        (data["Partner"] == "Yes") |
        (data["Dependents"] == "Yes")
    ).astype(int)

    data["is_month_to_month"] = (
        data["Contract"] == "Month-to-month"
    ).astype(int)

    return data


def predict_customers(input_file):
    customers = pd.read_csv(input_file)

    customer_ids = (
        customers["customerID"]
        if "customerID" in customers.columns
        else pd.Series(range(1, len(customers) + 1))
    )

    customers = add_features(customers)

    X_new = customers.drop(
        columns=["customerID", "Churn"],
        errors="ignore"
    )

    probabilities = model.predict_proba(X_new)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    results = pd.DataFrame({
        "customerID": customer_ids,
        "Churn_Prediction": np.where(
            predictions == 1, "Yes", "No"
        ),
        "Churn_Probability": probabilities.round(4)
    })

    results.to_csv(BASE_DIR / "predictions.csv", index=False)

    print("Predictions saved to predictions.csv")
    print(results.head())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_new.py input.csv")
    else:
        predict_customers(sys.argv[1])
