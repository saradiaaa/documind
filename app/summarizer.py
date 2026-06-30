import streamlit as st
from transformers import pipeline
from .utils import logger

@st.cache_resource
def load_summarizer():
    logger.info("Loading summarization model (flan-t5-small)...")
    return pipeline("summarization", model="google/flan-t5-small", device=-1)

def summarize_text(text: str, max_length: int = 150) -> str:
    if not text or len(text) < 50:
        return "Text too short to summarize."
    summarizer = load_summarizer()
    input_text = text[:1000]
    try:
        result = summarizer(input_text, max_length=max_length, min_length=30, do_sample=False)
        return result[0]['summary_text']
    except Exception as e:
        logger.error(f"Summarization failed: {e}")
        return "Could not generate summary."