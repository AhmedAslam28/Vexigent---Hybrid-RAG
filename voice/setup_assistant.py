"""
setup_assistant.py  —  Index the call-support knowledge base
=============================================================
Loads the support documents into the SAME Qdrant collection as the web app,
under the support tenant (SUPPORT_TENANT_ID, default "support"). The voice
server answers calls with the same hybrid retrieval — no separate index,
no separate embedding model, no extra API key.

Run once (and again whenever the docs change):
    python voice/setup_assistant.py platform_documentation.docx faq.docx troubleshooting.docx

Accepts .docx, .pdf, .txt, .md. Re-running replaces the previous copy of a file.
Point QDRANT_URL at the same Qdrant server the API and voice server use.
"""

import logging
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import db  # noqa: E402
import rag_service  # noqa: E402
from loaders import load_text_file  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("setup_assistant")

SUPPORT_TENANT_ID = os.environ.get("SUPPORT_TENANT_ID", "support")
DEFAULT_DOC_FILES = ["platform_documentation.docx", "faq.docx", "troubleshooting.docx"]


def index_file(path: str) -> int:
    name = Path(path).name
    db.init_db()
    for old in db.list_files(SUPPORT_TENANT_ID):
        if old["filename"] == name:
            rag_service.delete_file_vectors(SUPPORT_TENANT_ID, old["file_id"])
            db.delete_file(SUPPORT_TENANT_ID, old["file_id"])
    file_id = str(uuid.uuid4())
    db.add_file(file_id, SUPPORT_TENANT_ID, name, "text", topic="support")
    docs = load_text_file(path, name)
    n = rag_service.index_documents(docs, SUPPORT_TENANT_ID, file_id, name, "text", topic="support")
    db.update_file(file_id, stage="indexed", chunk_count=n)
    return n


def main(paths):
    logger.info("Indexing support docs into tenant %r", SUPPORT_TENANT_ID)
    total = 0
    for path in paths:
        if not os.path.exists(path):
            logger.warning("Not found, skipping: %s", path)
            continue
        n = index_file(path)
        total += n
        logger.info("✓ %s → %d chunks", path, n)
    if not total:
        logger.warning("No files indexed. Pass the support documents as arguments.")
    else:
        logger.info("Done: %d chunks. Start the voice server with: python voice/twilio_server.py", total)


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT_DOC_FILES)
