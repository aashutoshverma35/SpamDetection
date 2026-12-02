"""
Interactive Streamlit Web Dashboard for Spam/Ham SMS Classifier
Run with:
    streamlit run app.py
"""

import os
import joblib
import pandas as pd
import streamlit as st
from spam_classifier import TextCleaner

MODEL_PATH = "spam_model.joblib"
DATA_PATH = "spam.csv"
CM_PATH = "screenshots/confusion_matrix.png"

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ SMS Spam Detection Dashboard")
st.markdown(
    "Detect whether an incoming SMS or text message is **Spam** or **Ham (Legitimate)** using an ML-powered text classification pipeline."
)

# Load model
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

model = load_model()

# Sidebar
st.sidebar.header("⚙️ Model & Project Info")
st.sidebar.markdown(
    """
    - **Architecture:** TF-IDF (1-2 N-grams) + Multinomial Naive Bayes
    - **Accuracy:** ~98.8%
    - **Precision:** ~97.6% (Low false positives)
    - **Recall:** ~93.1%
    - **ROC-AUC:** ~0.992
    """
)

if os.path.exists(CM_PATH):
    st.sidebar.subheader("Confusion Matrix")
    st.sidebar.image(CM_PATH, caption="Holdout Test Set Performance", use_container_width=True)

# Main UI Tabs
tab_single, tab_batch, tab_about = st.tabs(["🔍 Live Single Prediction", "📂 Batch CSV Analyzer", "📊 Model Insights"])

with tab_single:
    st.subheader("Test an SMS Message")
    
    preset_example = st.selectbox(
        "Choose a sample preset or write your own below:",
        [
            "Custom (Type below)",
            "Congratulations! You've won a $1,000 Walmart gift card. Click http://bit.ly/claim now!",
            "Hey mom, I will be home around 7:30 PM for dinner.",
            "URGENT: Your account has been suspended due to unauthorized access. Call 0800-123456 immediately.",
            "Are we still on for our team sync at 2 PM?",
            "WINNER!! As a valued customer you have been selected to receive a £900 prize reward! Claim code: 8273.",
        ]
    )

    initial_text = "" if preset_example == "Custom (Type below)" else preset_example
    user_input = st.text_area("Enter SMS text:", value=initial_text, height=120, placeholder="Paste or type text message here...")

    col1, col2 = st.columns([1, 4])
    with col1:
        classify_btn = st.button("Classify Message", type="primary", use_container_width=True)

    if classify_btn:
        if not user_input.strip():
            st.warning("⚠️ Please provide a message to classify.")
        elif model is None:
            st.error("Model file not found. Please train the model first by running `python spam_classifier.py`.")
        else:
            pred_idx = model.predict([user_input])[0]
            probs = model.predict_proba([user_input])[0]
            spam_prob = probs[1]
            ham_prob = probs[0]

            st.write("---")
            if pred_idx == 1:
                st.error(f"🚨 **Prediction: SPAM** ({spam_prob:.1%} confidence)")
            else:
                st.success(f"✅ **Prediction: HAM (Legitimate)** ({ham_prob:.1%} confidence)")

            c_ham, c_spam = st.columns(2)
            c_ham.metric(label="Ham Probability", value=f"{ham_prob:.2%}")
            c_spam.metric(label="Spam Probability", value=f"{spam_prob:.2%}")

            st.progress(float(spam_prob), text=f"Spam Risk Score: {spam_prob:.1%}")

with tab_batch:
    st.subheader("Bulk SMS Analysis from CSV")
    uploaded_file = st.file_uploader("Upload a CSV file with a text column", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write("Preview of uploaded dataset:")
        st.dataframe(batch_df.head(), use_container_width=True)

        text_col = st.selectbox("Select message column:", batch_df.columns)

        if st.button("Run Batch Classification"):
            if model is None:
                st.error("Model file not found.")
            else:
                with st.spinner("Classifying messages..."):
                    preds = model.predict(batch_df[text_col].astype(str))
                    probs = model.predict_proba(batch_df[text_col].astype(str))[:, 1]
                    batch_df["Prediction"] = ["SPAM" if p == 1 else "HAM" for p in preds]
                    batch_df["Spam_Probability"] = probs.round(4)

                st.success(f"Classified {len(batch_df)} messages!")
                
                counts = batch_df["Prediction"].value_counts()
                c1, c2 = st.columns(2)
                c1.metric("Ham Count", counts.get("HAM", 0))
                c2.metric("Spam Count", counts.get("SPAM", 0))

                st.dataframe(batch_df[[text_col, "Prediction", "Spam_Probability"]], use_container_width=True)

                csv_data = batch_df.to_csv(index=False).encode("utf-8")
                st.download_button("Download Annotated CSV", csv_data, "classified_messages.csv", "text/csv")

with tab_about:
    st.subheader("Dataset & Model Architecture")
    st.markdown(
        """
        - **Dataset:** SMS Spam Collection (~5,170 deduplicated SMS records)
        - **Preprocessing:** Tokenization, lowercasing, URL token replacement (`url`), number replacement (`num`), punctuation removal.
        - **Feature Engineering:** Sublinear TF-IDF Vectorizer with unigrams and bigrams.
        - **Class Imbalance Handling:** Stratified sampling and threshold calibrated precision optimization.
        """
    )
