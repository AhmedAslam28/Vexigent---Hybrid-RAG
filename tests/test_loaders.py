"""Each text extension gets the right loader (no more PyPDFLoader for .txt)."""

import zipfile

import pytest
from langchain_community.document_loaders import CSVLoader, Docx2txtLoader, PyPDFLoader, TextLoader

from loaders import detect_content_type, html_to_documents, load_text_file, loader_for


@pytest.mark.parametrize("ext,cls", [
    (".pdf", PyPDFLoader), (".docx", Docx2txtLoader), (".csv", CSVLoader),
    (".txt", TextLoader), (".md", TextLoader), (".json", TextLoader), (".TXT", TextLoader),
])
def test_loader_for_extension(ext, cls):
    assert loader_for(f"file{ext}") is cls


def test_unknown_extension_has_no_loader():
    with pytest.raises(ValueError):
        loader_for("x.exe")


@pytest.mark.parametrize("name,ct", [
    ("a.pdf", "text"), ("a.docx", "text"), ("a.md", "text"), ("a.png", "image"),
    ("a.JPG", "image"), ("a.mp3", "audio"), ("a.mp4", "video"), ("a.exe", None),
])
def test_detect_content_type(name, ct):
    assert detect_content_type(name) == ct


def test_txt_and_md_load_as_text(tmp_path):
    p = tmp_path / "notes.md"
    p.write_text("# Title\n\nHéllo wörld — unicode survives.", encoding="utf-8")
    docs = load_text_file(str(p), "notes.md")
    assert "Héllo wörld" in docs[0].page_content
    assert docs[0].metadata["source"] == "notes.md"        # display name, not server path


def test_csv_loads_one_doc_per_row(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("name,code\nalpha,AX-1\nbeta,BX-2\n", encoding="utf-8")
    docs = load_text_file(str(p), "t.csv")
    assert len(docs) == 2 and "BX-2" in docs[1].page_content


def test_docx_loads(tmp_path):
    p = tmp_path / "d.docx"
    body = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:body><w:p><w:r><w:t>Docx paragraph ZETA-42</w:t></w:r></w:p></w:body></w:document>')
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        z.writestr("word/document.xml", body)
    docs = load_text_file(str(p), "d.docx")
    assert "ZETA-42" in docs[0].page_content


def test_html_to_documents_strips_scripts():
    docs = html_to_documents("<html><title>T</title><script>evil()</script><p>Visible text</p></html>", "https://x")
    assert "Visible text" in docs[0].page_content and "evil" not in docs[0].page_content
