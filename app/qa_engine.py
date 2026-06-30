import streamlit as st
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util
import numpy as np
from .utils import logger

@st.cache_resource
def load_qa_pipeline():
    return pipeline("question-answering", model="distilbert-base-cased-distilled-squad", device=-1)

@st.cache_resource
def load_embedder():
    return SentenceTransformer('all-MiniLM-L6-v2')

def chunk_text(text: str, chunk_size: int = 500) -> list:
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - 100):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks

def answer_question(question: str, context: str) -> dict:
    if not question or not context:
        return {"answer": "Please provide both question and document.", "score": 0.0}
    if len(context.split()) < 600:
        qa = load_qa_pipeline()
        try:
            result = qa(question=question, context=context[:1000])
            return {"answer": result['answer'], "score": result['score']}
        except Exception as e:
            return {"answer": f"Error: {e}", "score": 0.0}
    chunks = chunk_text(context)
    embedder = load_embedder()
    qa = load_qa_pipeline()
    question_emb = embedder.encode(question, convert_to_tensor=True)
    chunk_embs = embedder.encode(chunks, convert_to_tensor=True)
    scores = util.cos_sim(question_emb, chunk_embs)[0]
    best_idx = np.argmax(scores.cpu().numpy())
    best_chunk = chunks[best_idx]
    try:
        result = qa(question=question, context=best_chunk)
        return {"answer": result['answer'], "score": result['score']}
    except Exception as e:
        return {"answer": f"Error: {e}", "score": 0.0}