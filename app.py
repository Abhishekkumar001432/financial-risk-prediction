import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Financial Risk & Bankruptcy Predictor",
    page_icon="🏦",
    layout="centered",
)

st.title("🏦 Financial Risk Analysis & Bankruptcy Predictor")
st.write(
    "This app uses a trained **Logistic Regression** model to predict company bankruptcy risk based on 6 core risk indicators."
)
st.markdown("---")


@st.cache_resource
def load_artifacts():
    # Primary path matching your current folder setup
    possible_model_paths = [
        "notebooks/saved_models/best_model.pkl",
        "saved_models/best_model.pkl",
        "models/best_model.pkl",
    ]
    possible_encoder_paths = [
        "notebooks/saved_models/label_encoder.pkl",
        "saved_models/label_encoder.pkl",
        "models/label_encoder.pkl",
    ]

    model_path = next((p for p in possible_model_paths if os.path.exists(p)), None)
    encoder_path = next(
        (p for p in possible_encoder_paths if os.path.exists(p)), None
    )

    if not model_path or not encoder_path:
        raise FileNotFoundError(
            "Model artifacts missing. Run Part 9 in your notebook first."
        )

    return joblib.load(model_path), joblib.load(encoder_path)


try:
    model, encoder = load_artifacts()
    st.success("✅ Model artifacts loaded successfully!")
except Exception as e:
    st.error(f"⚠️ Error loading artifacts: {e}")
    st.stop()

st.subheader("📋 Enter Company Financial Risk Profile")

risk_options = {
    "Low / Weak (0.0)": 0.0,
    "Medium (0.5)": 0.5,
    "High / Strong (1.0)": 1.0,
}

col1, col2 = st.columns(2)

with col1:
    ind_risk = st.radio(
        "Industrial Risk", options=list(risk_options.keys()), index=0, key="ind"
    )
    mgt_risk = st.radio(
        "Management Risk", options=list(risk_options.keys()), index=0, key="mgt"
    )
    fin_flex = st.radio(
        "Financial Flexibility",
        options=list(risk_options.keys()),
        index=0,
        key="fin",
    )

with col2:
    cred = st.radio(
        "Credibility", options=list(risk_options.keys()), index=0, key="cred"
    )
    comp = st.radio(
        "Competitiveness", options=list(risk_options.keys()), index=0, key="comp"
    )
    op_risk = st.radio(
        "Operating Risk", options=list(risk_options.keys()), index=0, key="op"
    )

st.markdown("---")

if st.button("🔍 Analyze Bankruptcy Risk", use_container_width=True):
    input_df = pd.DataFrame(
        [[
            risk_options[ind_risk],
            risk_options[mgt_risk],
            risk_options[fin_flex],
            risk_options[cred],
            risk_options[comp],
            risk_options[op_risk],
        ]],
        columns=[
            "industrial_risk",
            "management_risk",
            "financial_flexibility",
            "credibility",
            "competitiveness",
            "operating_risk",
        ],
    )

    pred_num = model.predict(input_df)[0]
    pred_label = encoder.inverse_transform([pred_num])[0]
    probabilities = model.predict_proba(input_df)[0]

    st.subheader("📊 Prediction Results")

    if pred_label.lower() == "bankruptcy":
        st.error(
            f"⚠️ **HIGH RISK ALERT:** The company profile indicates **{pred_label.upper()}**."
        )
    else:
        st.success(
            f"🎉 **STABLE FINANCIAL HEALTH:** The company profile indicates **{pred_label.upper()}**."
        )

    prob_df = pd.DataFrame(
        [probabilities],
        columns=[str(cls).title() for cls in encoder.classes_],
    )
    st.dataframe(prob_df.style.format("{:.2%}"), use_container_width=True)