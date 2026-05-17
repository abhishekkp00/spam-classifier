from pathlib import Path
import re
from datetime import datetime
import io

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


def analyze_message(text: str) -> dict:
    """Analyze message for patterns and characteristics."""
    word_count = len(text.split())
    char_count = len(text)
    special_chars = len(re.findall(r"[^a-zA-Z0-9\s]", text))
    exclamation_marks = text.count("!")
    questions = text.count("?")
    all_caps_ratio = len(re.findall(r"[A-Z]", text)) / max(len(re.findall(r"[a-zA-Z]", text)), 1)

    urgency_keywords = [
        "urgent", "act now", "limited time", "hurry", "rush", "expires",
        "claim", "verify", "confirm", "update", "alert", "winner", "congratulations",
        "free", "win", "reward", "bonus", "prize", "click", "call"
    ]
    urgency_score = sum(1 for kw in urgency_keywords if kw in text.lower())

    suspicious_patterns = 0
    if exclamation_marks > 2:
        suspicious_patterns += 1
    if all_caps_ratio > 0.3:
        suspicious_patterns += 1
    if special_chars > 5:
        suspicious_patterns += 1
    if "http" in text or "www" in text or "@" in text:
        suspicious_patterns += 1
    if re.search(r"\d{4,}", text):
        suspicious_patterns += 1

    confidence_level = "Low" if urgency_score + suspicious_patterns <= 2 else (
        "Medium" if urgency_score + suspicious_patterns <= 4 else "High"
    )

    return {
        "words": word_count,
        "chars": char_count,
        "special_chars": special_chars,
        "exclamation": exclamation_marks,
        "questions": questions,
        "all_caps_ratio": all_caps_ratio,
        "urgency_score": urgency_score,
        "suspicious_patterns": suspicious_patterns,
        "confidence_level": confidence_level
    }


def get_confidence_color(prob: float) -> str:
    """Get color based on probability."""
    if prob < 0.3:
        return "🟢"
    elif prob < 0.7:
        return "🟡"
    else:
        return "🔴"


def get_message_length_category(length: int) -> str:
    """Categorize message by length."""
    if length < 50:
        return "Very Short"
    elif length < 100:
        return "Short"
    elif length < 150:
        return "Medium"
    else:
        return "Long"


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
    .analysis-box {
        border-radius: 10px;
        padding: 12px;
        border-left: 4px solid #3b82f6;
        background: rgba(59, 130, 246, 0.1);
        margin-bottom: 8px;
    }
    .history-item {
        border-left: 3px solid #10b981;
        padding: 10px;
        margin-bottom: 10px;
        border-radius: 4px;
        background: rgba(16, 185, 129, 0.05);
    }
    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: 0.85rem;
        margin-top: 40px;
        padding-top: 20px;
        border-top: 1px solid rgba(148, 163, 184, 0.25);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">📩 SMS Spam Classifier</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Advanced spam detection with real-time analysis & prediction history.</div>',
    unsafe_allow_html=True,
)

model, vectorizer = load_artifacts()

if model is None or vectorizer is None:
    st.error("Model artifacts not found. Run all cells in sms_spam_classifier.ipynb first.")
    st.stop()

df = load_dataset(DATA_PATH)

if "sample_text" not in st.session_state:
    st.session_state.sample_text = ""
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

with st.sidebar:
    st.header("⚙️ Controls & Settings")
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
    st.caption("💡 Tip: Keep full message text for better prediction quality.")

col_top1, col_top2, col_top3, col_top4 = st.columns(4)
col_top1.metric("Total messages", f"{len(df):,}")
col_top2.metric("Spam", f"{int(df['target'].sum()):,}")
col_top3.metric("Ham", f"{int((df['target'] == 0).sum()):,}")
spam_ratio = float(df["target"].mean() * 100)
col_top4.metric("Spam ratio", f"{spam_ratio:.1f}%")

tab1, tab2, tab3, tab4 = st.tabs(["🔎 Predictor", "📊 Analysis", "📈 History", "📉 Insights"])

with tab1:
    st.subheader("Enter Message to Classify")
    input_sms = st.text_area(
        "Enter SMS text",
        value=st.session_state.sample_text,
        height=140,
        placeholder="Congratulations! You have won a free ticket. Reply WIN now!",
    )

    c1, c2, c3 = st.columns([1, 1, 1])
    predict_clicked = c1.button("🔍 Predict", width="stretch")
    analyze_clicked = c2.button("📋 Analyze", width="stretch")
    clear_clicked = c3.button("🗑️ Clear", width="stretch")

    if clear_clicked:
        st.session_state.sample_text = ""
        st.rerun()

    if predict_clicked or analyze_clicked:
        if not input_sms.strip():
            st.warning("⚠️ Please enter a message first.")
        else:
            cleaned_text = transform_text(input_sms)
            vector_input = vectorizer.transform([cleaned_text])
            prediction = int(model.predict(vector_input)[0])

            spam_probability = None
            if hasattr(model, "predict_proba"):
                spam_probability = float(model.predict_proba(vector_input)[0][1])

            history_item = {
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "message": input_sms[:50] + "..." if len(input_sms) > 50 else input_sms,
                "prediction": "SPAM" if prediction == 1 else "HAM",
                "confidence": spam_probability if spam_probability else 0.5,
            }
            st.session_state.prediction_history.insert(0, history_item)
            if len(st.session_state.prediction_history) > 10:
                st.session_state.prediction_history.pop()

            st.markdown('<div class="result-card">', unsafe_allow_html=True)

            col_res1, col_res2 = st.columns([2, 1])
            with col_res1:
                if prediction == 1:
                    st.error("🚨 SPAM DETECTED")
                else:
                    st.success("✅ NOT SPAM (HAM)")

            with col_res2:
                if spam_probability is not None:
                    confidence_color = get_confidence_color(spam_probability)
                    st.metric(
                        "Confidence",
                        f"{spam_probability:.1%}",
                        delta=confidence_color,
                    )

            if spam_probability is not None:
                st.progress(spam_probability, text=f"Spam Probability: {spam_probability:.2%}")

            st.caption(f"📝 Tokens: {cleaned_text[:150]}{'...' if len(cleaned_text) > 150 else ''}")
            st.markdown("</div>", unsafe_allow_html=True)

with tab2:
    st.subheader("💬 Message Analysis Panel")

    if input_sms.strip():
        analysis = analyze_message(input_sms)

        col_a1, col_a2, col_a3, col_a4 = st.columns(4)
        col_a1.metric("📊 Words", analysis["words"])
        col_a2.metric("🔤 Characters", analysis["chars"])
        col_a3.metric("❗ Special Chars", analysis["special_chars"])
        col_a4.metric("⚡ Urgency Score", analysis["urgency_score"])

        st.divider()

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.markdown('<div class="analysis-box">', unsafe_allow_html=True)
            st.write(f"**Exclamation Marks:** {analysis['exclamation']}")
            st.write(f"**Question Marks:** {analysis['questions']}")
            st.write(f"**All Caps Ratio:** {analysis['all_caps_ratio']:.1%}")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_b2:
            st.markdown('<div class="analysis-box">', unsafe_allow_html=True)
            st.write(f"**Suspicious Patterns:** {analysis['suspicious_patterns']}/5")
            st.write(f"**Message Length:** {get_message_length_category(analysis['chars'])}")
            st.write(f"**Risk Level:** {analysis['confidence_level']}")
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("👉 Enter a message in the Predictor tab to see detailed analysis.")

with tab3:
    st.subheader("📜 Prediction History")

    if st.session_state.prediction_history:
        col_h1, col_h2 = st.columns([3, 1])
        with col_h2:
            if st.button("📥 Export as CSV"):
                history_df = pd.DataFrame(st.session_state.prediction_history)
                csv = history_df.to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name=f"spam_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )

        for idx, item in enumerate(st.session_state.prediction_history, 1):
            with st.container():
                st.markdown('<div class="history-item">', unsafe_allow_html=True)
                col1, col2, col3 = st.columns([2, 1, 1])

                with col1:
                    st.write(f"**{idx}. {item['message']}**")
                with col2:
                    pred_emoji = "🚨" if item["prediction"] == "SPAM" else "✅"
                    st.write(f"{pred_emoji} {item['prediction']}")
                with col3:
                    st.write(f"⏰ {item['timestamp']}")

                st.caption(f"Confidence: {item['confidence']:.1%}")
                st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("📭 No predictions yet. Make a prediction to see history.")

with tab4:
    st.subheader("📊 Dataset Insights")

    col_i1, col_i2 = st.columns(2)

    with col_i1:
        st.write("**Spam vs Ham Distribution**")
        chart_data = (
            df["label"].value_counts().rename_axis("class").reset_index(name="count").set_index("class")
        )
        st.bar_chart(chart_data)

    with col_i2:
        st.write("**Message Length Analysis**")
        df["msg_length"] = df["message"].str.len()
        df["length_category"] = df["msg_length"].apply(get_message_length_category)
        length_dist = df.groupby(["length_category", "label"]).size().unstack(fill_value=0)
        st.bar_chart(length_dist)

    st.divider()
    st.subheader("📋 Sample Messages")
    st.dataframe(df[["label", "message"]].sample(10, random_state=42), width="stretch")

st.markdown(
    """
    <div class="footer">
    <p>🤖 <strong>SMS Spam Classifier v2.0</strong> | Model: LogisticRegression | Accuracy: 97.6% | Trained: 5,169 messages</p>
    <p>Features: Real-time Analysis | Prediction History | Message Insights | Spam Evolution</p>
    </div>
    """,
    unsafe_allow_html=True,
)
