from pathlib import Path
import re

import joblib
import streamlit as st

st.set_page_config(page_title="Movie review sentiment", page_icon="🎬")


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).resolve().parents[1] / "imdb_sentiment.joblib")


def set_review(text):
    st.session_state.review = text


st.caption("IMDB  /  SENTIMENT ANALYSIS")
st.title("Did they like the movie?")
st.write("Enter an English review to see whether the model reads it as positive or negative.")
examples = [
    ("Try a rave", "Beautifully acted and wonderfully funny. I loved every minute!"),
    ("Try a pan", "A boring, pointless mess with terrible acting. A waste of time."),
    ("Clear", ""),
]
for column, (label, sample) in zip(st.columns(3), examples):
    column.button(label, on_click=set_review, args=(sample,), use_container_width=True)

review = st.text_area("Movie review", key="review", height=160,
                      placeholder="The opening scene had me hooked...", max_chars=10000)
if st.button("Analyze review", type="primary"):
    text = " ".join(re.sub(r"<br\s*/?>", " ", review.lower()).split())
    if not text:
        st.warning("Enter a review first.")
    else:
        model = load_model()
        features = model.named_steps["tfidf"].transform([text])
        if features.nnz == 0:
            st.warning("No familiar words found. Try a longer English review.")
        elif model.steps[-1][1].predict(features)[0] == "positive":
            st.success("Prediction: Positive")
        else:
            st.info("Prediction: Negative")

st.divider()
st.caption("Trained on IMDb reviews using TF-IDF and Naive Bayes. The model has no neutral category and can misread sarcasm or mixed opinions.")
