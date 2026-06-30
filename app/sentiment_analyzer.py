import streamlit as st
from transformers import pipeline

@st.cache_resource
def load_sentiment_pipeline():
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english", device=-1)

def analyze_sentiment(text: str) -> dict:
    if not text or len(text.strip()) < 5:
        return {"label": "NEUTRAL", "score": 0.0}
    sentiment_pipe = load_sentiment_pipeline()
    truncated = text[:512]
    try:
        result = sentiment_pipe(truncated)[0]
        return {"label": result['label'], "score": result['score']}
    except Exception as e:
        return {"label": "ERROR", "score": 0.0}