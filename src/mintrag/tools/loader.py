import json
from hashlib import sha256
from pathlib import Path

import pymupdf

from mintrag.config import IngestionConfig
from mintrag.exceptions import (
    DocumentLoadError,
    DocumentNotFoundError,
    UnsupportedDocumentTypeError,
)
from mintrag.ports import DocumentReceiver
from mintrag.schemas import Document


class Receiver(DocumentReceiver):
    def __init__(self, config: IngestionConfig) -> None:

        self.config = config


    def load(self, source: Path) -> Document:
        try:
            path = Path(source).expanduser().resolve(strict=True)
        except FileNotFoundError as error:
            raise DocumentNotFoundError(f"Document not found: {source}") from error
        except OSError as error:
            raise DocumentLoadError(f"Could not access document: {source}") from error

        if not path.is_file():
            raise DocumentLoadError(f"Document source is not a file: {path}")
        if path.suffix.lower() not in self.config.supportedFormats:
            raise UnsupportedDocumentTypeError(
                f"Unsupported document type {path.suffix!r}; supported formats: "
                f"{', '.join(sorted(self.config.supportedFormats))}"
            )

        try:
            if path.suffix.lower() == ".pdf":
                text = self.readPDFFile(path)
            else:
                text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError, pymupdf.FileDataError) as error:
            raise DocumentLoadError(f"Could not read document: {path}") from error

        documentID = json.dumps([str(path), text], ensure_ascii=False).encode("utf-8")
        return Document(
            documentID=sha256(documentID).hexdigest(),
            source=str(path),
            text=text,
        )



    def readPDFFile(self, source: Path) -> str:
        paragraphs: list[str] = []

        try:
            with pymupdf.open(source) as document:
                for page in document:
                    for block in page.get_text("blocks"):
                        text = block[4].strip()
                        if text:
                            paragraphs.append(text)
        except (pymupdf.FileDataError, OSError) as error:
            raise DocumentLoadError(f"Could not parse PDF document: {source}") from error

        return "\n\n".join(paragraphs)

