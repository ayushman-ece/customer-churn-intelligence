
import numpy as np
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_FILE = DATA_DIR / "customer_churn.csv"


def generate_dataset(rows=1200, seed=42):
    rng = np.random.default_rng(seed)

    tenure = rng.integers(1, 73, rows)
    monthly_charges = rng.uniform(20, 120, rows).round(2)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        rows,
        p=[0.55, 0.25, 0.20]
    )
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"],
        rows,
        p=[0.35, 0.50, 0.15]
    )
    support_calls = rng.integers(0, 8, rows)
    payment_method = rng.choice(
        ["Electronic check", "Credit card", "Bank transfer"],
        rows
    )
    paperless_billing = rng.choice(
        ["Yes", "No"], rows, p=[0.7, 0.3]
    )

    # Synthetic churn probability rules
    score = (
        -1.4
        + (contract == "Month-to-month") * 1.1
        + (contract == "Two year") * -1.0
        + (tenure < 12) * 0.8
        + (support_calls >= 4) * 0.65
        + (monthly_charges > 85) * 0.35
        + (internet_service == "Fiber optic") * 0.25
        + (payment_method == "Electronic check") * 0.35
        + (paperless_billing == "Yes") * 0.15
    )

    probability = 1 / (1 + np.exp(-score))
    churn = rng.binomial(1, probability)

    df = pd.DataFrame({
        "tenure_months": tenure,
        "monthly_charges": monthly_charges,
        "contract": contract,
        "internet_service": internet_service,
        "support_calls": support_calls,
        "payment_method": payment_method,
        "paperless_billing": paperless_billing,
        "churn": churn
    })

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    return df


if __name__ == "__main__":
    dataset = generate_dataset()

    print("Dataset generated successfully!")
    print(f"Records: {len(dataset)}")
    print(f"Churned customers: {dataset['churn'].sum()}")
    print(f"Saved to: {OUTPUT_FILE}")
