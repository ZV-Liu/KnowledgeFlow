from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)


SUPPORTED_TYPES = {"pdf", "doc", "docx", "md", "txt"}


def _ext_from_filename(filename: str) -> str:
    lower = filename.lower()
    for ext in (".pdf", ".docx", ".doc", ".md", ".txt"):
        if lower.endswith(ext):
            return ext[1:]
    return ""


def detect_filetype_with_llm(filename: str, chat_model) -> str:
    """Ask LLM to classify the filetype from the filename.
    Returns one of: pdf|doc|docx|md|txt. Falls back to extension if unclear.
    """
    fallback = _ext_from_filename(filename)
    try:
        prompt = (
            "You classify a filename to one of: pdf, doc, docx, md, txt.\n"
            "Rules: Respond with only the single label, no punctuation or spaces.\n"
            f"Filename: {filename}"
        )
        resp = chat_model.invoke(prompt)
        label = (resp.content or "").strip().lower()
        label = label.split()[0] if label else ""
        if label in SUPPORTED_TYPES:
            return label
    except Exception:
        pass
    return fallback or "txt"


def load_documents(path: str, chat_model) -> List[Document]:
    kind = detect_filetype_with_llm(path, chat_model)
    if kind == "pdf":
        loader = PyPDFLoader(path)
    elif kind in {"docx", "doc"}:
        loader = Docx2txtLoader(path)
    else:
        # treat md/txt as plain text
        loader = TextLoader(path, autodetect_encoding=True)
    return loader.load()


