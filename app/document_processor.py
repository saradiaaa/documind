import io
import pdfplumber
from docx import Document
from .utils import logger

def extract_text_from_bytes(file_bytes: bytes, file_type: str):
    try:
        if file_type == "application/pdf":
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                text = "".join(page.extract_text() or "" for page in pdf.pages)
            return text
        elif file_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            doc = Document(io.BytesIO(file_bytes))
            text = "\n".join([para.text for para in doc.paragraphs])
            return text
        elif file_type == "text/plain":
            return file_bytes.decode("utf-8")
        else:
            return None
    except Exception as e:
        logger.error(f"Error extracting text: {e}")
        return None

def clean_text(text: str) -> str:
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " ".join(lines)