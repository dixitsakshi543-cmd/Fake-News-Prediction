
import streamlit as st
import joblib
import re
from pathlib import Path

# ---------------- PAGE CONFIGURATION ----------------
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="wide"
)

# ---------------- FILE PATHS ----------------
BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = "Fake_News_Prediction.pkl"
VECTORIZER_NAME = "Fake_News_Prediction_Vectorizer.pkl"


# ---------------- FIND FILES ----------------
def find_file(filename):
    possible_paths = [
        BASE_DIR / "models" / filename,
        BASE_DIR / filename
    ]

    for path in possible_paths:
        if path.is_file():
            return path

    return None


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_resource
def load_vectorizer(path):
    return joblib.load(path)


model_path = find_file(MODEL_NAME)
vectorizer_path = find_file(VECTORIZER_NAME)

model = None
vectorizer = None

if model_path:
    try:
        model = load_model(str(model_path))
    except Exception as e:
        st.error(f"Model loading error: {e}")

if vectorizer_path:
    try:
        vectorizer = load_vectorizer(str(vectorizer_path))
    except Exception as e:
        st.error(f"Vectorizer loading error: {e}")


# ---------------- TEXT PREPROCESSING ----------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #172554;
    text-align: center;
}

.subtitle {
    color: #475569;
    text-align: center;
    font-size: 16px;
    margin-bottom: 25px;
}

div.stButton > button {
    background-color: #1d4ed8;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 12px 25px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #1e40af;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("📰 Fake News Detection")
    st.write("NLP and Machine Learning based news classification.")

    st.divider()

    st.subheader("Model Status")

    if model is not None:
        st.success("Model loaded successfully")
        st.caption(f"Location: {model_path.relative_to(BASE_DIR)}")
    else:
        st.error("Model not found or loading failed")

    if vectorizer is not None:
        st.success("Vectorizer loaded successfully")
        st.caption(f"Location: {vectorizer_path.relative_to(BASE_DIR)}")
    else:
        st.error("Vectorizer not found or loading failed")

    with st.expander("View available project files"):
        for file in sorted(BASE_DIR.rglob("*")):
            if file.is_file() and ".git" not in file.parts:
                st.text(str(file.relative_to(BASE_DIR)))


# ---------------- MAIN HEADER ----------------
st.markdown(
    '<div class="main-title">Fake News Detection System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Analyze news headlines and articles using Natural Language Processing and Machine Learning.</div>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- NEWS PREDICTION ----------------
if model is None or vectorizer is None:

    st.error(
        "The model or vectorizer could not be loaded. "
        "Please check the Model Status in the sidebar."
    )

    st.info(
        "Expected files inside the models folder:\n\n"
        "1. Fake_News_Prediction.pkl\n\n"
        "2. Fake_News_Prediction_Vectorizer.pkl"
    )

else:

    st.subheader("Analyze a News Article")

    news_text = st.text_area(
        "Enter your news headline or article:",
        height=180,
        placeholder="Paste your news headline or article here..."
    )

    if st.button("Analyze News", use_container_width=True):

        if not news_text.strip():
            st.warning("Please enter a news headline or article.")

        else:
            try:
                cleaned_text = clean_text(news_text)

                transformed_text = vectorizer.transform(
                    [cleaned_text]
                )

                prediction = model.predict(
                    transformed_text
                )[0]

                st.divider()
                st.subheader("Prediction Result")

                # Check label mapping against your notebook.
                label = str(prediction).strip().lower()

                if label in ["1", "real", "true"]:
                    st.success("REAL NEWS")
                elif label in ["0", "fake", "false"]:
                    st.error("FAKE NEWS")
                else:
                    st.info(f"Model Prediction: {prediction}")

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(
                        transformed_text
                    )[0]

                    confidence = max(probabilities) * 100

                    st.metric(
                        "Prediction Confidence",
                        f"{confidence:.2f}%"
                    )

                    st.progress(float(confidence / 100))

                st.caption(
                    "Prediction is based on the trained machine learning "
                    "model and does not independently verify the news."
                )

            except Exception as e:
                st.error(f"Prediction error: {e}")


# ---------------- PROJECT INFORMATION ----------------
st.divider()

st.subheader("About This Project")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### NLP")
    st.write("Natural Language Processing for text analysis.")

with col2:
    st.markdown("### Machine Learning")
    st.write("News classification using a trained ML model.")

with col3:
    st.markdown("### Python")
    st.write("Python, Scikit-learn, Joblib and Streamlit.")

st.divider()

st.caption("Fake News Detection | Machine Learning Project")
