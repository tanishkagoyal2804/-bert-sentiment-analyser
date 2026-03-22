import streamlit as st
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = r"C:\Bert sentiment analyser\model\bert sentiment"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model

def predict(text, tokenizer, model):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
        padding=True
    )
    inputs.pop("token_type_ids", None)

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=-1)
    pred  = torch.argmax(probs, dim=-1).item()
    score = probs[0][pred].item()

    label = "POSITIVE" if pred == 1 else "NEGATIVE"
    return label, score

st.set_page_config(
    page_title="Sentiment Analyser",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Sentiment Analyser")
st.caption("Fine-tuned DistilBERT · IMDB dataset · 93% accuracy")
st.markdown("---")

tokenizer, model = load_model()

tab1, tab2 = st.tabs(["Single review", "Batch CSV upload"])

with tab1:
    st.subheader("Analyse a single review")
    text = st.text_area(
        "Enter any review or sentence:",
        placeholder="Type something like: This movie was absolutely amazing...",
        height=130
    )
    if st.button("Analyse sentiment", type="primary"):
        if text.strip():
            with st.spinner("Analysing..."):
                label, score = predict(text, tokenizer, model)

            is_pos = label == "POSITIVE"
            col1, col2 = st.columns(2)
            col1.metric("Sentiment", "Positive" if is_pos else "Negative")
            col2.metric("Confidence", f"{score:.1%}")
            st.progress(score)

            color = "green" if is_pos else "red"
            msg   = "Positive sentiment detected." if is_pos else "Negative sentiment detected."
            st.markdown(
                "<p style='color:" + color + ";font-size:14px'>" + msg + "</p>",
                unsafe_allow_html=True
            )
        else:
            st.warning("Please enter some text first.")

with tab2:
    st.subheader("Analyse multiple reviews")
    st.write("Upload a CSV file with a column named **text**.")

    sample = pd.DataFrame({
        "text": [
            "This product is absolutely amazing!",
            "Worst experience ever. Very disappointed.",
            "It was okay, nothing special."
        ]
    })
    st.download_button(
        "Download sample CSV",
        sample.to_csv(index=False),
        "sample_reviews.csv",
        mime="text/csv"
    )

    uploaded = st.file_uploader("Upload your CSV", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        if "text" not in df.columns:
            st.error("CSV must have a column named 'text'")
        else:
            sentiments = []
            confidences = []
            with st.spinner(f"Analysing {len(df)} rows..."):
                for t in df["text"].tolist():
                    lbl, scr = predict(str(t), tokenizer, model)
                    sentiments.append(lbl)
                    confidences.append(f"{scr:.1%}")

            df["sentiment"]  = sentiments
            df["confidence"] = confidences

            st.success(f"Done! Analysed {len(df)} reviews.")
            st.dataframe(df, use_container_width=True)

            pos = sentiments.count("POSITIVE")
            col1, col2 = st.columns(2)
            col1.metric("Positive reviews", pos)
            col2.metric("Negative reviews", len(df) - pos)

            st.download_button(
                "Download results as CSV",
                df.to_csv(index=False),
                "sentiment_results.csv",
                mime="text/csv"
            )

st.markdown("---")
st.caption("Built by Tanishka Goyal · MCA (AI) · Parul University")