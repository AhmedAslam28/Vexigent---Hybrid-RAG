"""
loaders.py — Pick the right document loader for each text-like file type.

Exports
-------
detect_content_type()  "text" | "image" | "audio" | "video" by extension (None if unsupported).
loader_for()           The LangChain loader class used for a text extension.
load_text_file()       Load a text-like file into Documents.
html_to_documents()    Turn fetched HTML into a Document (website ingestion).
"""

import logging
import re
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import (
    CSVLoader, Docx2txtLoader, PyPDFLoader, TextLoader,
)
from langchain_core.documents import Document

from config import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, TEXT_EXTENSIONS, VIDEO_EXTENSIONS

logger = logging.getLogger(__name__)

_LOADERS = {
    ".pdf":  PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".csv":  CSVLoader,
    ".txt":  TextLoader,
    ".md":   TextLoader,
    ".json": TextLoader,
}


def detect_content_type(path: str) -> Optional[str]:
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXTENSIONS: return "image"
    if ext in AUDIO_EXTENSIONS: return "audio"
    if ext in VIDEO_EXTENSIONS: return "video"
    if ext in TEXT_EXTENSIONS:  return "text"
    return None


def loader_for(path: str):
    ext = Path(path).suffix.lower()
    if ext not in _LOADERS:
        raise ValueError(f"No text loader for {ext!r}")
    return _LOADERS[ext]


def load_text_file(path: str, display_name: str = None) -> List[Document]:
    """Load a text-like file. `source` metadata is the display name, never the server path."""
    cls = loader_for(path)
    # Try UTF-8 first (the platform default may be cp1252), then auto-detect.
    if cls is TextLoader:
        loader = TextLoader(path, encoding="utf-8", autodetect_encoding=True)
    elif cls is CSVLoader:
        loader = CSVLoader(path, encoding="utf-8", autodetect_encoding=True)
    else:
        loader = cls(path)
    docs = loader.load()
    name = display_name or Path(path).name
    for d in docs:
        d.metadata["source"] = name
        d.metadata["filename"] = name
    return docs


def html_to_documents(html: str, url: str) -> List[Document]:
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "template"]):
            tag.decompose()
        title = soup.title.get_text(strip=True) if soup.title else ""
        text = soup.get_text("\n")
    except ImportError:
        title = ""
        text = re.sub(r"(?is)<(script|style).*?</\1>", " ", html)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    if not text:
        return []
    return [Document(page_content=text, metadata={"source": url, "filename": url, "title": title})]
