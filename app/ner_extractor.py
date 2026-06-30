import spacy
from .utils import logger

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    logger.info("Downloading spaCy model...")
    spacy.cli.download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

def extract_entities(text: str, max_chars: int = 10000) -> dict:
    if not text:
        return {}
    doc = nlp(text[:max_chars])
    entities = {}
    for ent in doc.ents:
        if ent.label_ not in entities:
            entities[ent.label_] = set()
        entities[ent.label_].add(ent.text)
    return {k: list(v) for k, v in entities.items()}