
import streamlit as st
from transformers import pipeline

@st.cache_resource
def load_model():
    return pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli"
    )

classifier = load_model()

categories = ["Battery", "Performance", "Screen", "Price"]

st.title("Electronics Review Analyzer")
st.write("Enter your electronics product review.")

review = st.text_area("Your review:")

if st.button("Analyze"):
    if review.strip():
        result = classifier(review, candidate_labels=categories)

        st.success(f"Topic: {result['labels'][0]}")
        st.write(f"Score: {result['scores'][0]:.2%}")
    else:
        st.warning("Please enter a review.")
