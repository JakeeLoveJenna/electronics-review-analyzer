import streamlit as st
import re
import torch
from transformers import pipeline

st.set_page_config(
    page_title="Electronics Review Analyzer",
    page_icon="💻",
    layout="wide"
)

@st.cache_resource
def load_model():
    return pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli"
    )

classifier = load_model()

categories = ["Battery", "Performance", "Screen", "Price"]

# Sidebar
with st.sidebar:
    st.header("Project Information")
    st.write("Model: BART-large-MNLI")
    st.write("Method: Zero-shot Classification")
    st.write("Environment: Local")

    st.divider()

    st.subheader("Categories")
    st.write("🔋 Battery")
    st.write("⚡ Performance")
    st.write("🖥️ Screen")
    st.write("💰 Price")

# Main interface
st.title("💻 Electronics Review Analyzer")
st.caption("AI-powered electronics review classification")

st.divider()

st.subheader("Analyze a review")
mode = st.radio(
    "Classification Mode:",
    ["Single-label", "Multi-label"],
    horizontal=True
)
threshold = st.slider(
    "Classification Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.7,
    step=0.05
)
review = st.text_area(
    "Enter your electronics product review:",
    height=150,
    placeholder="Example: The battery lasts for two days."
)

if st.button("Analyze", type="primary"):

    if not review.strip():
        st.warning("Please enter a review.")

    elif not re.search(r"[a-zA-Z]{2,}", review):
        st.error("Invalid input. Please enter an English review.")

    else:
        with st.spinner("Analyzing your review..."):

            model = classifier.model
            tokenizer = classifier.tokenizer
            scores = {}

            for label in categories:

                hypothesis = f"This review mentions {label}."

                inputs = tokenizer(
                    review,
                    hypothesis,
                    return_tensors="pt",
                    truncation=True,
                    max_length=1024
                ).to(model.device)

                with torch.inference_mode():
                    logits = model(**inputs).logits

                probabilities = torch.softmax(logits, dim=1)

                entailment_id = model.config.label2id["entailment"]

                scores[label] = probabilities[0, entailment_id].item()

            ranked = sorted(
                scores.items(),
                key=lambda x: x[1],
                reverse=True
            )

        st.divider()
        st.subheader("Classification Results")

        valid = [
            (label, score)
            for label, score in ranked
            if score >= threshold
        ]

        if not valid:
            st.warning("No relevant electronics topic detected.")

        elif mode == "Single-label":
            label, score = valid[0]

            st.metric("Predicted Topic", label)
            st.metric("Classification Score", f"{score:.2%}")

        else:
            for label, score in valid:
                st.success(f"{label}: {score:.2%}")

        st.divider()
        st.subheader("All Classification Scores")

        for label, score in ranked:
            st.write(f"{label}: {score:.2%}")
            st.progress(float(score))