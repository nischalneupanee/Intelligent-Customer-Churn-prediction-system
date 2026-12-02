"""Intelligent Customer Churn Prediction System (Streamlit App)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import DATASET_PATH, MODELS_DIR
from src.data_loader import load_and_validate_dataset
from src.evaluate import build_comparison_table
from src.model_insights import (
    get_feature_importance_df,
    load_evaluation_results,
)
from src.predict import (
    InputValidationError,
    load_metadata,
    load_model_pipeline,
    predict_churn,
)
from src.visualization import (
    plot_churn_by_category,
    plot_churn_distribution,
    plot_churn_rate_by_category,
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_numeric_distribution_by_churn,
    plot_roc_curves,
    plot_threshold_tradeoff,
)

st.set_page_config(
    page_title="Intelligent Customer Churn Prediction System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle, clean styling for metrics and section spacing
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.85rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_dataset() -> tuple[pd.DataFrame, dict]:
    """Load and validate the Telco Customer Churn dataset."""
    return load_and_validate_dataset(filepath=DATASET_PATH, auto_download=False)


@st.cache_data(show_spinner=False)
def get_eval_and_metadata() -> tuple[dict, dict]:
    """Load persisted evaluation results and model metadata."""
    return load_evaluation_results(MODELS_DIR), load_metadata(MODELS_DIR)


def render_business_dashboard(df: pd.DataFrame, validation: dict) -> None:
    """Section A: High-level business KPIs and churn overview."""
    st.header("Business Dashboard")
    st.caption(
        "Executive overview of customer retention, churn volume, and key behavioral patterns "
        "from the IBM Telco Customer Churn dataset."
    )

    total_customers = validation["num_rows"]
    churned = validation["churn_count"]
    retained = validation["retained_count"]
    churn_rate = validation["churn_rate"]
    avg_monthly = float(df["MonthlyCharges"].mean())
    avg_tenure = float(df["tenure"].mean())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Churned Customers", f"{churned:,}")
    c3.metric("Retained Customers", f"{retained:,}")
    c4.metric("Overall Churn Rate", f"{churn_rate:.2%}")

    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        fig_dist = plot_churn_distribution(df)
        st.pyplot(fig_dist)
        plt.close(fig_dist)

    with col_right:
        fig_contract = plot_churn_rate_by_category(
            df, "Contract", title="Churn Rate (%) by Contract Type"
        )
        st.pyplot(fig_contract)
        plt.close(fig_contract)

    st.subheader("Key Business Observations")
    b1, b2, b3 = st.columns(3)
    with b1:
        st.info(
            f"**Average Monthly Charge:** ${avg_monthly:.2f}\n\n"
            "Churned customers tend to carry higher monthly charges on average than retained customers."
        )
    with b2:
        st.info(
            f"**Average Customer Tenure:** {avg_tenure:.1f} months\n\n"
            "Churn is heavily concentrated among newer customers in their first 12 months."
        )
    with b3:
        m2m_rate = (df.loc[df["Contract"] == "Month-to-month", "Churn"] == "Yes").mean()
        st.info(
            f"**Month-to-Month Churn Rate:** {m2m_rate:.1%}\n\n"
            "Month-to-month contracts show substantially higher churn than one- or two-year contracts."
        )


def render_eda_section(df: pd.DataFrame) -> None:
    """Section B: Interactive Exploratory Data Analysis."""
    st.header("Exploratory Data Analysis")
    st.caption(
        "Explore customer demographics, service subscriptions, and billing patterns associated with churn. "
        "Note: Observed relationships reflect statistical associations, not proven causation."
    )

    with st.expander("Filter Customer Segment", expanded=False):
        f1, f2 = st.columns(2)
        contracts = sorted(df["Contract"].unique().tolist())
        selected_contracts = f1.multiselect(
            "Contract Type", options=contracts, default=contracts
        )
        internet_opts = sorted(df["InternetService"].unique().tolist())
        selected_internet = f2.multiselect(
            "Internet Service", options=internet_opts, default=internet_opts
        )

    filtered_df = df[
        df["Contract"].isin(selected_contracts)
        & df["InternetService"].isin(selected_internet)
    ]

    if filtered_df.empty:
        st.warning("No records match the selected filters. Adjust the filter criteria.")
        return

    st.write(f"Showing **{len(filtered_df):,}** of **{len(df):,}** customers.")

    row1_left, row1_right = st.columns(2)
    with row1_left:
        fig = plot_churn_distribution(filtered_df)
        st.pyplot(fig)
        plt.close(fig)
    with row1_right:
        fig = plot_churn_by_category(
            filtered_df, "Contract", title="Churn by Contract Type"
        )
        st.pyplot(fig)
        plt.close(fig)

    row2_left, row2_right = st.columns(2)
    with row2_left:
        fig = plot_numeric_distribution_by_churn(
            filtered_df, "tenure", title="Customer Tenure Distribution by Churn"
        )
        st.pyplot(fig)
        plt.close(fig)
    with row2_right:
        fig = plot_numeric_distribution_by_churn(
            filtered_df,
            "MonthlyCharges",
            title="Monthly Charges Distribution by Churn",
            use_boxplot=True,
        )
        st.pyplot(fig)
        plt.close(fig)

    row3_left, row3_right = st.columns(2)
    with row3_left:
        fig = plot_churn_rate_by_category(
            filtered_df, "PaymentMethod", title="Churn Rate (%) by Payment Method"
        )
        st.pyplot(fig)
        plt.close(fig)
    with row3_right:
        fig = plot_churn_by_category(
            filtered_df, "InternetService", title="Churn by Internet Service"
        )
        st.pyplot(fig)
        plt.close(fig)

    row4_left, row4_right = st.columns(2)
    with row4_left:
        fig = plot_churn_rate_by_category(
            filtered_df, "SeniorCitizen", title="Churn Rate (%) by Senior Citizen Status"
        )
        st.pyplot(fig)
        plt.close(fig)
    with row4_right:
        fig = plot_churn_by_category(
            filtered_df, "TechSupport", title="Churn by Technical Support Availability"
        )
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Numerical Feature Correlations")
    fig_corr = plot_correlation_heatmap(filtered_df)
    st.pyplot(fig_corr)
    plt.close(fig_corr)


def render_model_comparison(eval_data: dict, metadata: dict) -> None:
    """Section C: Model performance comparison, confusion matrices, and ROC curves."""
    st.header("Model Comparison & Evaluation")
    selected_model = eval_data["selected_model"]
    st.success(f"**Selected Model:** {selected_model}")
    st.write(eval_data["selection_rationale"])

    st.info(
        "**Why Accuracy Alone Is Misleading:** In this dataset, 73.5% of customers did not churn. "
        "A naive model predicting 'No' for every customer would achieve 73.5% accuracy while missing 100% of "
        "churning customers (0% Recall). Therefore, model selection prioritizes **Recall** and **F1-Score** "
        "alongside **ROC-AUC**."
    )

    test_results = eval_data["test_results"]
    comp_df = build_comparison_table(test_results)

    st.subheader("Held-Out Test Set Performance (20% Stratified Split)")
    styled_df = comp_df.style.format(
        {
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-Score": "{:.4f}",
            "ROC-AUC": "{:.4f}",
        }
    )
    st.dataframe(styled_df, width="stretch", hide_index=True)

    with st.expander("5-Fold Cross-Validation Results (Training Set Model Selection)"):
        cv_df = pd.DataFrame(eval_data["cv_results"]).T.reset_index()
        cv_df.columns = ["Model", "CV Accuracy", "CV Precision", "CV Recall", "CV F1-Score", "CV ROC-AUC"]
        st.dataframe(
            cv_df.style.format(
                {
                    "CV Accuracy": "{:.4f}",
                    "CV Precision": "{:.4f}",
                    "CV Recall": "{:.4f}",
                    "CV F1-Score": "{:.4f}",
                    "CV ROC-AUC": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    st.subheader("Confusion Matrices (Test Set)")
    cm_cols = st.columns(len(test_results))
    for col, (model_name, metrics) in zip(cm_cols, test_results.items()):
        with col:
            fig_cm = plot_confusion_matrix(metrics["confusion_matrix"], model_name)
            st.pyplot(fig_cm)
            plt.close(fig_cm)

    col_roc, col_thresh = st.columns(2)
    with col_roc:
        st.subheader("ROC Curve Comparison")
        fig_roc = plot_roc_curves(test_results)
        st.pyplot(fig_roc)
        plt.close(fig_roc)

    with col_thresh:
        st.subheader("Threshold Sensitivity (Training CV)")
        tradeoff_records = eval_data["threshold_tradeoffs_cv"][selected_model]
        tradeoff_df = pd.DataFrame(tradeoff_records)
        fig_tr = plot_threshold_tradeoff(tradeoff_df, selected_model)
        st.pyplot(fig_tr)
        plt.close(fig_tr)


def render_prediction_section(metadata: dict) -> None:
    """Section D: Interactive customer churn prediction form."""
    st.header("Customer Churn Prediction")
    st.caption(
        "Enter a customer's profile below to estimate their churn probability using the saved "
        "preprocessing and classification pipeline."
    )

    model_options = list(metadata["model_artifacts"].keys())
    default_idx = model_options.index(metadata["selected_model"])
    chosen_model = st.selectbox(
        "Classification Model",
        options=model_options,
        index=default_idx,
        help="Defaults to the selected model from cross-validation.",
    )

    with st.form("churn_prediction_form"):
        st.subheader("1. Customer Information")
        c1, c2, c3, c4 = st.columns(4)
        gender = c1.selectbox("Gender", ["Female", "Male"])
        senior_citizen = c2.selectbox("Senior Citizen", ["No", "Yes"])
        partner = c3.selectbox("Partner", ["No", "Yes"])
        dependents = c4.selectbox("Dependents", ["No", "Yes"])

        st.subheader("2. Service Information")
        s1, s2, s3 = st.columns(3)
        phone_service = s1.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = s2.selectbox(
            "Multiple Lines", ["No", "Yes", "No phone service"]
        )
        internet_service = s3.selectbox(
            "Internet Service", ["Fiber optic", "DSL", "No"]
        )

        s4, s5, s6 = st.columns(3)
        online_security = s4.selectbox(
            "Online Security", ["No", "Yes", "No internet service"]
        )
        online_backup = s5.selectbox(
            "Online Backup", ["No", "Yes", "No internet service"]
        )
        device_protection = s6.selectbox(
            "Device Protection", ["No", "Yes", "No internet service"]
        )

        s7, s8, s9 = st.columns(3)
        tech_support = s7.selectbox(
            "Tech Support", ["No", "Yes", "No internet service"]
        )
        streaming_tv = s8.selectbox(
            "Streaming TV", ["No", "Yes", "No internet service"]
        )
        streaming_movies = s9.selectbox(
            "Streaming Movies", ["No", "Yes", "No internet service"]
        )

        st.subheader("3. Account Information")
        a1, a2, a3 = st.columns(3)
        tenure = a1.number_input("Tenure (Months)", min_value=0, max_value=120, value=6)
        contract = a2.selectbox(
            "Contract", ["Month-to-month", "One year", "Two year"]
        )
        paperless_billing = a3.selectbox("Paperless Billing", ["Yes", "No"])

        a4, a5, a6 = st.columns(3)
        payment_method = a4.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = a5.number_input(
            "Monthly Charges ($)", min_value=0.0, max_value=500.0, value=75.0, step=1.0
        )
        total_charges = a6.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=20000.0,
            value=float(tenure * monthly_charges),
            step=10.0,
        )

        submitted = st.form_submit_button("Predict Churn", type="primary", width="stretch")

    if submitted:
        customer_payload = {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "tenure": tenure,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }
        try:
            result = predict_churn(customer_payload, model_name=chosen_model, models_dir=MODELS_DIR)
        except InputValidationError as exc:
            st.error(f"Invalid customer input: {exc}")
            return

        st.markdown("---")
        st.subheader("Prediction Result")

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Predicted Outcome", result["prediction_label"])
        r2.metric("Churn Probability", f"{result['churn_probability']:.1%}")
        r3.metric("Retention Probability", f"{result['retention_probability']:.1%}")
        r4.metric("Risk Tier", result["risk_level"])

        st.progress(
            min(max(result["churn_probability"], 0.0), 1.0),
            text=f"Estimated Churn Probability ({result['selected_model']}): {result['churn_probability']:.1%}",
        )

        if result["top_contributing_factors"]:
            st.subheader("Model-Supported Contributing Factors")
            factors_df = pd.DataFrame(result["top_contributing_factors"])
            st.dataframe(factors_df, width="stretch", hide_index=True)

        st.caption(
            "**Disclaimer:** Predictions are statistical probability estimates derived from historical "
            "customer patterns in the IBM Telco dataset and are not guarantees of individual customer behavior."
        )


def render_model_insights(eval_data: dict, metadata: dict) -> None:
    """Section E: Feature importance, interpretability concepts, and limitations."""
    st.header("Model Insights & Interpretability")
    st.caption(
        "Understand which customer attributes most strongly influence model predictions, "
        "how linear coefficients differ from tree importances, and key modeling limitations."
    )

    model_choice = st.selectbox(
        "Inspect Feature Importance / Coefficients For:",
        options=list(metadata["model_artifacts"].keys()),
        index=list(metadata["model_artifacts"].keys()).index(metadata["selected_model"]),
    )
    pipeline, _, _ = load_model_pipeline(model_name=model_choice, models_dir=MODELS_DIR)
    imp_df = get_feature_importance_df(pipeline, top_n=12)

    col_chart, col_table = st.columns([1.3, 1.0])
    with col_chart:
        fig_imp = plot_feature_importance(imp_df, model_choice)
        st.pyplot(fig_imp)
        plt.close(fig_imp)
    with col_table:
        st.subheader("Top Features")
        st.dataframe(imp_df, width="stretch", hide_index=True)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Importance vs. Correlation vs. Causation")
        st.markdown(
            "- **Predictive Importance:** Measures how heavily a model relies on a feature (via log-odds "
            "coefficients or tree split impurity reduction) to separate churned from retained customers.\n"
            "- **Correlation:** Measures linear co-movement between two variables across the dataset.\n"
            "- **Causation:** Requires controlled experimentation or causal inference; observational churn "
            "models identify *who* is at risk, not *why* they will definitely leave."
        )
    with c2:
        st.subheader("Model Limitations & Business Next Steps")
        st.markdown(
            "- **Static Snapshot:** The dataset lacks temporal usage trends (e.g., declining support calls or "
            "recent billing disputes).\n"
            "- **Class Imbalance Trade-off:** Using `class_weight='balanced'` boosts Recall (~78%) at the cost "
            "of lower Precision (~50%), meaning outreach campaigns should expect false positives.\n"
            "- **Next Steps to Investigate:** Test targeted retention offers for month-to-month fiber-optic "
            "customers in their first 12 months and evaluate electronic-check friction."
        )


def main() -> None:
    """Main Streamlit entry point."""
    st.title("🛡️ Intelligent Customer Churn Prediction System")
    st.markdown("**Supervised Binary Classification Dashboard**")

    try:
        df, validation = get_dataset()
    except FileNotFoundError as exc:
        st.error(
            f"Dataset not found. Please run `python -m src.data_loader` to download it.\n\nDetails: {exc}"
        )
        return

    try:
        eval_data, metadata = get_eval_and_metadata()
    except FileNotFoundError as exc:
        st.error(
            f"Trained models not found. Please run `python -m src.train` first.\n\nDetails: {exc}"
        )
        return

    with st.sidebar:
        st.header("Navigation")
        section = st.radio(
            "Select Section",
            [
                "A. Business Dashboard",
                "B. Exploratory Data Analysis",
                "C. Model Comparison",
                "D. Customer Churn Prediction",
                "E. Model Insights",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.subheader("System Status")
        st.write(f"**Selected Model:** {metadata['selected_model']}")
        st.write(f"**Dataset Rows:** {validation['num_rows']:,}")
        st.write(f"**Threshold:** {metadata['classification_threshold']:.2f}")
        st.caption("Project 02/15 — Machine Learning Portfolio")

    if section == "A. Business Dashboard":
        render_business_dashboard(df, validation)
    elif section == "B. Exploratory Data Analysis":
        render_eda_section(df)
    elif section == "C. Model Comparison":
        render_model_comparison(eval_data, metadata)
    elif section == "D. Customer Churn Prediction":
        render_prediction_section(metadata)
    elif section == "E. Model Insights":
        render_model_insights(eval_data, metadata)


if __name__ == "__main__":
    main()
