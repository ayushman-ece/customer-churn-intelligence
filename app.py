
from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from data_generator import generate_dataset
from model import train_model, predict_customer


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "customer_churn.csv"


st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📉",
    layout="wide"
)


@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        generate_dataset()

    return pd.read_csv(DATA_FILE)


@st.cache_resource
def load_model():
    df = load_data()
    return train_model(df)


def show_metrics(df, metrics):
    total = len(df)
    churned = int(df["churn"].sum())
    retained = total - churned
    churn_rate = churned / total * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", total)
    c2.metric("Churned Customers", churned)
    c3.metric("Retained Customers", retained)
    c4.metric("Churn Rate", f"{churn_rate:.1f}%")

    st.caption(
        f"Model test accuracy: {metrics['accuracy']:.2%}"
    )


def show_analytics(df):
    st.subheader("📊 Customer Analytics")

    left, right = st.columns(2)

    with left:
        st.markdown("**Churn by Contract Type**")

        chart = pd.crosstab(
            df["contract"],
            df["churn"]
        ).rename(columns={
            0: "Retained",
            1: "Churned"
        })

        st.bar_chart(chart)

    with right:
        st.markdown("**Churn by Internet Service**")

        chart = pd.crosstab(
            df["internet_service"],
            df["churn"]
        ).rename(columns={
            0: "Retained",
            1: "Churned"
        })

        st.bar_chart(chart)

    st.divider()

    st.markdown("**Customer Churn Distribution**")

    distribution = (
        df["churn"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    st.bar_chart(distribution.rename({
        0: "Retained",
        1: "Churned"
    }))


def show_evaluation(metrics):
    st.subheader("🧪 Model Evaluation")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    c2.metric("Precision", f"{metrics['precision']:.2%}")
    c3.metric("Recall", f"{metrics['recall']:.2%}")
    c4.metric("F1 Score", f"{metrics['f1']:.2%}")
    c5.metric("ROC-AUC", f"{metrics['roc_auc']:.2%}")

    st.caption(
        f"Evaluation uses {metrics['test_size']} held-out customers."
    )

    fig, ax = plt.subplots()

    image = ax.imshow(
        metrics["confusion_matrix"],
        cmap="Blues"
    )

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    ax.set_xticks([0, 1], ["Retained", "Churned"])
    ax.set_yticks([0, 1], ["Retained", "Churned"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i,
                str(metrics["confusion_matrix"][i, j]),
                ha="center",
                va="center"
            )

    fig.colorbar(image, ax=ax)
    st.pyplot(fig)
    plt.close(fig)


def show_prediction(model):
    st.subheader("🔍 Predict Individual Customer Churn")

    with st.form("customer_form"):

        c1, c2 = st.columns(2)

        with c1:
            tenure = st.slider(
                "Customer Tenure (Months)", 1, 72, 12
            )

            charges = st.number_input(
                "Monthly Charges (₹)",
                min_value=1.0,
                max_value=500.0,
                value=75.0
            )

            support_calls = st.slider(
                "Support Calls", 0, 10, 2
            )

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

        with c2:
            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Credit card",
                    "Bank transfer"
                ]
            )

            paperless = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

        submitted = st.form_submit_button(
            "Predict Churn Risk",
            use_container_width=True
        )

    if submitted:
        customer = {
            "tenure_months": tenure,
            "monthly_charges": charges,
            "contract": contract,
            "internet_service": internet,
            "support_calls": support_calls,
            "payment_method": payment,
            "paperless_billing": paperless
        }

        result = predict_customer(model, customer)

        st.divider()
        st.subheader("Prediction Result")

        c1, c2 = st.columns(2)

        c1.metric(
            "Churn Probability",
            f"{result['probability']:.1%}"
        )

        c2.metric(
            "Churn Risk",
            result["risk"]
        )

        st.progress(result["probability"])

        if result["risk"] == "High":
            st.error(
                "High predicted churn risk. "
                "Consider reviewing this customer's experience."
            )
        elif result["risk"] == "Medium":
            st.warning(
                "Moderate predicted churn risk. "
                "Consider monitoring this customer."
            )
        else:
            st.success(
                "Low predicted churn risk based on the model."
            )


def show_export(df, model):
    st.subheader("📥 Customer Prediction Report")

    customers = df.drop(columns=["churn"]).copy()

    customers["actual_churn"] = df["churn"].values

    customers["predicted_probability"] = (
        model.predict_proba(customers)[:, 1]
    )

    customers["predicted_churn"] = (
        model.predict(customers)
    )

    st.download_button(
        "Download Prediction CSV",
        data=customers.to_csv(index=False).encode("utf-8"),
        file_name="customer_churn_predictions.csv",
        mime="text/csv"
    )


def main():
    st.title("📉 Customer Churn Intelligence Dashboard")

    st.caption(
        "Predict customer churn, evaluate retention patterns, "
        "and identify customers who may need attention."
    )

    try:
        df = load_data()
        model, metrics = load_model()
    except Exception as error:
        st.error(f"Application initialization failed: {error}")
        return

    show_metrics(df, metrics)

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Analytics",
        "🔍 Prediction",
        "🧪 Model Evaluation",
        "📥 Export"
    ])

    with tab1:
        show_analytics(df)

    with tab2:
        show_prediction(model)

    with tab3:
        show_evaluation(metrics)

    with tab4:
        show_export(df, model)

    st.divider()

    st.caption(
        "This application uses synthetic demonstration data. "
        "Predictions are estimates, not guarantees of customer behavior."
    )


if __name__ == "__main__":
    main()
