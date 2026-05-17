from pathlib import Path
import re

import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "spam.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
VECTORIZER_PATH = ARTIFACTS_DIR / "vectorizer.joblib"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"


def transform_text(text: str) -> str:
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    stop_words = set(ENGLISH_STOP_WORDS)
    tokens = [token for token in tokens if token not in stop_words]
    return " ".join(tokens)


def load_dataset(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="latin-1")
    df = df.iloc[:, :2]
    df.columns = ["label", "message"]
    df = df.dropna().drop_duplicates()
    df["target"] = df["label"].map({"ham": 0, "spam": 1})
    return df


@st.cache_resource(show_spinner=False)
def load_artifacts():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


st.set_page_config(page_title="SMS Spam Classifier", page_icon="📩", layout="wide")
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #94a3b8;
        margin-bottom: 1.2rem;
    }
    .result-card {
        border-radius: 14px;
        padding: 16px;
        border: 1px solid rgba(148, 163, 184, 0.25);
        background: rgba(15, 23, 42, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">📩 SMS Spam Classifier</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Fast prediction app using your notebook-trained model artifacts.</div>',
    unsafe_allow_html=True,
)

model, vectorizer = load_artifacts()

if model is None or vectorizer is None:
    st.error("Model artifacts not found. Run all cells in sms_spam_classifier.ipynb first.")
    st.stop()

df = load_dataset(DATA_PATH)

if "sample_text" not in st.session_state:
    st.session_state.sample_text = ""

with st.sidebar:
    st.header("⚙️ Controls")
    st.caption(f"Loaded model: {type(model).__name__}")

    sample_messages = {
        "-- Select a sample message --": "",
        "Likely spam": "Congratulations! You won a free iPhone. Reply WIN now to claim.",
        "Likely ham": "Hey, I will reach by 7pm. Let's meet at the gate.",
        "Bank alert": "Your OTP is 493821. Do not share this with anyone.",
    }
    selected_label = st.selectbox("Try sample input", list(sample_messages.keys()))
    if st.button("Use selected sample"):
        st.session_state.sample_text = sample_messages[selected_label]

    st.divider()
    st.caption("Tip: Keep full message text for better prediction quality.")

col_top1, col_top2, col_top3, col_top4 = st.columns(4)
col_top1.metric("Total messages", f"{len(df):,}")
col_top2.metric("Spam", f"{int(df['target'].sum()):,}")
col_top3.metric("Ham", f"{int((df['target'] == 0).sum()):,}")
spam_ratio = float(df["target"].mean() * 100)
col_top4.metric("Spam ratio", f"{spam_ratio:.1f}%")

predict_tab, insights_tab = st.tabs(["🔎 Predictor", "📊 Insights"])


with predict_tab:
    input_sms = st.text_area(
        "Enter SMS text",
        value=st.session_state.sample_text,
        height=180,
        placeholder="Congratulations! You have won a free ticket. Reply WIN now!",
    )

    c1, c2 = st.columns([1, 1])
    predict_clicked = c1.button("Predict", width="stretch")
    clear_clicked = c2.button("Clear", width="stretch")

    if clear_clicked:
        st.session_state.sample_text = ""
        st.rerun()

    if predict_clicked:
        if not input_sms.strip():
            st.warning("Please enter a message.")
        else:
            cleaned_text = transform_text(input_sms)
            vector_input = vectorizer.transform([cleaned_text])
            prediction = int(model.predict(vector_input)[0])

            spam_probability = None
            if hasattr(model, "predict_proba"):
                spam_probability = float(model.predict_proba(vector_input)[0][1])

            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            if prediction == 1:
                st.error("🚨 Prediction: SPAM")
            else:
                st.success("✅ Prediction: HAM (Not Spam)")

            if spam_probability is not None:
                st.progress(spam_probability, text=f"Spam probability: {spam_probability:.2%}")
            st.caption(f"Processed tokens: {cleaned_text[:180]}{'...' if len(cleaned_text) > 180 else ''}")
            st.markdown("</div>", unsafe_allow_html=True)

with insights_tab:
    chart_data = (
        df["label"].value_counts().rename_axis("class").reset_index(name="count").set_index("class")
    )
    st.bar_chart(chart_data)
    st.dataframe(df[["label", "message"]].sample(8, random_state=42), width="stretch")