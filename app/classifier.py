import streamlit as st
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import fetch_20newsgroups
from sklearn.pipeline import Pipeline
from .utils import logger

MODEL_PATH = "models/document_classifier.pkl"

@st.cache_resource
def train_or_load_classifier():
    if os.path.exists(MODEL_PATH):
        logger.info("Loading existing classifier...")
        return joblib.load(MODEL_PATH)

    logger.info("Training new classifier...")
    categories = ['alt.atheism', 'soc.religion.christian', 'comp.graphics', 'sci.med']
    train_data = fetch_20newsgroups(subset='train', categories=categories, shuffle=True, random_state=42)
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english')),
        ('clf', LogisticRegression(max_iter=1000))
    ])
    pipeline.fit(train_data.data, train_data.target)
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    return pipeline

def classify_document(text: str) -> dict:
    if not text or len(text.strip()) < 20:
        return {"category": "Unknown", "confidence": 0.0}
    classifier = train_or_load_classifier()
    try:
        pred = classifier.predict([text[:2000]])[0]
        probs = classifier.predict_proba([text[:2000]])[0]
        confidence = max(probs)
        categories = ['alt.atheism', 'soc.religion.christian', 'comp.graphics', 'sci.med']
        display_map = {
            'alt.atheism': 'Religion/Atheism',
            'soc.religion.christian': 'Religion/Christian',
            'comp.graphics': 'Technology/Graphics',
            'sci.med': 'Science/Medicine'
        }
        cat_name = display_map.get(categories[pred], categories[pred])
        return {"category": cat_name, "confidence": round(confidence, 3)}
    except Exception as e:
        logger.error(f"Classification error: {e}")
        return {"category": "Error", "confidence": 0.0}