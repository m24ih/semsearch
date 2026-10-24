"""Unit tests for rich document extractors: DOCX, ODT, PPTX, EPUB, and Markdown frontmatter."""

import io
from pathlib import Path
import tempfile
import zipfile

import pytest

from krunner_semantic.extractors import (
    DocxExtractor,
    EpubExtractor,
    OdtExtractor,
    PptxExtractor,
    TextExtractor,
    default_registry,
)


def test_docx_extractor():
    with tempfile.TemporaryDirectory() as tmpdir:
        docx_path = Path(tmpdir) / "sample.docx"
        with zipfile.ZipFile(docx_path, "w") as z:
            xml_content = (
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:body>"
                "<w:p><w:r><w:t>Project Specification</w:t></w:r></w:p>"
                "<w:p><w:r><w:t>Confidential agreement details</w:t></w:r></w:p>"
                "</w:body></w:document>"
            )
            z.writestr("word/document.xml", xml_content)

        extractor = DocxExtractor()
        assert ".docx" in extractor.supported_extensions

        text = extractor.extract(docx_path)
        assert text is not None
        assert "Project Specification" in text
        assert "Confidential agreement details" in text


def test_odt_extractor():
    with tempfile.TemporaryDirectory() as tmpdir:
        odt_path = Path(tmpdir) / "document.odt"
        with zipfile.ZipFile(odt_path, "w") as z:
            xml_content = (
                '<office:document-content xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
                'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0">'
                "<office:body><text:p>OpenDocument Text from LibreOffice</text:p></office:body>"
                "</office:document-content>"
            )
            z.writestr("content.xml", xml_content)

        extractor = OdtExtractor()
        assert ".odt" in extractor.supported_extensions
        assert ".ods" in extractor.supported_extensions

        text = extractor.extract(odt_path)
        assert text is not None
        assert "OpenDocument Text from LibreOffice" in text


def test_pptx_extractor():
    with tempfile.TemporaryDirectory() as tmpdir:
        pptx_path = Path(tmpdir) / "presentation.pptx"
        with zipfile.ZipFile(pptx_path, "w") as z:
            slide1 = (
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                "<a:p><a:r><a:t>Quarterly Revenue Report</a:t></a:r></a:p></p:sld>"
            )
            slide2 = (
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                "<a:p><a:r><a:t>Q3 Growth Target: 25%</a:t></a:r></a:p></p:sld>"
            )
            z.writestr("ppt/slides/slide1.xml", slide1)
            z.writestr("ppt/slides/slide2.xml", slide2)

        extractor = PptxExtractor()
        assert ".pptx" in extractor.supported_extensions

        text = extractor.extract(pptx_path)
        assert text is not None
        assert "Quarterly Revenue Report" in text
        assert "Q3 Growth Target: 25%" in text


def test_epub_extractor():
    with tempfile.TemporaryDirectory() as tmpdir:
        epub_path = Path(tmpdir) / "book.epub"
        with zipfile.ZipFile(epub_path, "w") as z:
            ch1 = "<html><body><h1>Chapter 1</h1><p>The journey begins here.</p></body></html>"
            ch2 = "<html><body><h1>Chapter 2</h1><p>Deep in the vector space.</p></body></html>"
            z.writestr("OEBPS/chapter1.xhtml", ch1)
            z.writestr("OEBPS/chapter2.xhtml", ch2)

        extractor = EpubExtractor()
        assert ".epub" in extractor.supported_extensions

        text = extractor.extract(epub_path)
        assert text is not None
        assert "The journey begins here" in text
        assert "Deep in the vector space" in text


def test_markdown_obsidian_frontmatter_and_tags():
    with tempfile.TemporaryDirectory() as tmpdir:
        md_path = Path(tmpdir) / "obsidian_note.md"
        content = """---
title: "KRunner Semantic Architecture"
tags:
  - search
  - ai
  - kde
aliases:
  - "Smart Search"
status: published
---

# Introduction

This note describes the system design. Remember to check #priority tag.
"""
        md_path.write_text(content, encoding="utf-8")

        extractor = TextExtractor()
        extracted = extractor.extract(md_path)
        assert extracted is not None

        # Verify frontmatter properties are preserved
        assert "KRunner Semantic Architecture" in extracted
        assert "search" in extracted
        assert "kde" in extracted
        assert "Smart Search" in extracted
        assert "Introduction" in extracted
        assert "#priority" in extracted


def test_default_registry_supports_new_formats():
    assert default_registry.can_extract(Path("doc.docx"))
    assert default_registry.can_extract(Path("doc.odt"))
    assert default_registry.can_extract(Path("doc.ods"))
    assert default_registry.can_extract(Path("slides.pptx"))
    assert default_registry.can_extract(Path("book.epub"))
