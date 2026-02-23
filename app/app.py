import streamlit as st
import sys
import os

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from src.predict import predict_fraud

# Page config
st.set_page_config(page_title="Fraud Detection", layout="centered")
st.title("💳 Fraud Transaction Detection")

st.markdown("Enter transaction details below:")

# -----------------------------
# Input Section
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    step = st.number_input(
        "Transaction Step",
        min_value=0,
        value=1,
        help="Time step of the transaction"
    )
    amount = st.number_input("Transaction Amount", min_value=0.0)
    oldbalanceOrg = st.number_input("Sender Balance Before", min_value=0.0)
    newbalanceOrig = st.number_input("Sender Balance After", min_value=0.0)

with col2:
    oldbalanceDest = st.number_input("Receiver Balance Before", min_value=0.0)
    newbalanceDest = st.number_input("Receiver Balance After", min_value=0.0)
    transaction_type = st.selectbox(
        "Transaction Type",
        ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    )

# -----------------------------
# Threshold Control
# -----------------------------
st.markdown("### ⚙️ Detection Sensitivity")
threshold = st.slider(
    "Fraud Detection Threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.5,
    step=0.05,
    help="Higher value = stricter fraud detection"
)

# -----------------------------
# Pre-validation Warnings
# -----------------------------
if newbalanceOrig != oldbalanceOrg - amount:
    st.warning("⚠️ Sender balance does not match the transaction amount")

# -----------------------------
# Prediction
# -----------------------------
if st.button("Detect Fraud"):
    features = {
        "step": step,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest,
        "type": transaction_type
    }

    pred, prob = predict_fraud(features)

    st.markdown("---")

    # Risk score
    risk_score = int(prob * 100)
    st.metric("Transaction Risk Score", f"{risk_score}/100")

    # Confidence bar
    st.progress(min(prob, 1.0))
    st.caption(f"Fraud Probability: {prob:.2%}")

    # Final decision (threshold-based)
    if prob >= threshold:
        st.error("🚨 Fraud Detected")
    else:
        st.success("✅ Transaction Safe")

    # -----------------------------
    # Explainability Section
    # -----------------------------
    reasons = []

    if amount > 200000:
        reasons.append("High transaction amount")

    if oldbalanceOrg - newbalanceOrig != amount:
        reasons.append("Sender balance inconsistency")

    if transaction_type in ["TRANSFER", "CASH_OUT"]:
        reasons.append("High-risk transaction type")

    if reasons:
        st.markdown("### 🔍 Key Fraud Indicators")
        for r in reasons:
            st.write(f"- {r}")
    else:
        st.markdown("### 🔍 Key Fraud Indicators")
        st.write("- No strong fraud indicators detected")

st.markdown("---")
st.caption("This system uses machine learning with rule-based interpretability for secure digital transactions.")
