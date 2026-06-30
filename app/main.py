import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st
from app.document_processor import extract_text_from_bytes, clean_text
from app.summarizer import summarize_text
from app.qa_engine import answer_question
from app.classifier import classify_document
from app.sentiment_analyzer import analyze_sentiment
from app.ner_extractor import extract_entities
from app.utils import get_file_hash, ensure_directories

st.set_page_config(page_title="DocuMind AI", page_icon="📄", layout="wide")
st.title("📄 DocuMind: Intelligent Document Analysis")
st.markdown("**LLM + NLP + ML + DL** — Upload a document and explore insights.")

ensure_directories()

if "processed_text" not in st.session_state:
    st.session_state.processed_text = ""
if "file_hash" not in st.session_state:
    st.session_state.file_hash = ""

with st.sidebar:
    st.header("📂 Upload Document")
    uploaded_file = st.file_uploader("Choose a file (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"])
    if uploaded_file is not None:
        file_bytes = uploaded_file.read()
        file_hash = get_file_hash(file_bytes)
        file_type = uploaded_file.type
        if file_hash != st.session_state.file_hash:
            with st.spinner("Extracting text..."):
                raw_text = extract_text_from_bytes(file_bytes, file_type)
                if raw_text:
                    st.session_state.processed_text = clean_text(raw_text)
                    st.session_state.file_hash = file_hash
                    st.success("Document processed successfully!")
                else:
                    st.error("Failed to extract text. Try another file.")
        else:
            st.info("Using cached document.")

if st.session_state.processed_text:
    text = st.session_state.processed_text
    st.info(f"📝 Extracted {len(text.split())} words.")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Summary", "❓ Q&A", "🏷️ Classification", "😊 Sentiment", "🔍 Entities"])
    with tab1:
        st.subheader("AI-Generated Summary")
        if st.button("Generate Summary", type="primary"):
            with st.spinner("Summarizing..."):
                summary = summarize_text(text)
                st.markdown(f"> {summary}")
    with tab2:
        st.subheader("Ask Questions About the Document")
        question = st.text_input("Enter your question:")
        if question and st.button("Get Answer"):
            with st.spinner("Searching..."):
                result = answer_question(question, text)
                st.markdown(f"**Answer:** {result['answer']}")
                st.caption(f"Confidence: {result['score']:.3f}")
    with tab3:
        st.subheader("Document Classification (ML)")
        if st.button("Classify Document"):
            with st.spinner("Classifying..."):
                result = classify_document(text)
                st.metric("Predicted Category", result['category'])
                st.metric("Confidence", f"{result['confidence']*100:.1f}%")
    with tab4:
        st.subheader("Sentiment Analysis (Deep Learning)")
        paragraphs = text.split('\n')
        selected_para = st.selectbox("Select a paragraph:", options=[p for p in paragraphs if len(p.strip()) > 20][:10])
        if selected_para and st.button("Analyze Sentiment"):
            with st.spinner("Running BERT..."):
                result = analyze_sentiment(selected_para)
                if result['label'] == "POSITIVE":
                    st.success(f"😊 Positive (score: {result['score']:.3f})")
                elif result['label'] == "NEGATIVE":
                    st.error(f"😞 Negative (score: {result['score']:.3f})")
                else:
                    st.info(f"Neutral (score: {result['score']:.3f})")
    with tab5:
        st.subheader("Named Entity Recognition (spaCy)")
        if st.button("Extract Entities"):
            with st.spinner("Processing..."):
                entities = extract_entities(text)
                if entities:
                    for label, values in entities.items():
                        st.write(f"**{label}:** {', '.join(values[:10])}")
                else:
                    st.info("No entities found.")
else:
    st.info("👈 Please upload a document to get started.")
st.divider()
st.caption("Built with Streamlit · Hugging Face · spaCy · scikit-learn")