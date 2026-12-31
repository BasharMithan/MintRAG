"""Loads the document files, chunks them and build a Document object out of the document."""
from pathlib import Path

from mintrag.config import IngestionConfig
from mintrag.ports import Ingestion
from mintrag.schemas import Document
from mintrag.tools import Chunker, Receiver


class IngestionEngine(Ingestion):

    def __init__(self, config: IngestionConfig) -> None:
        self.config = config
        self.receiver = Receiver(self.config)
        self.chunker = Chunker(self.config)

    def load(self, source: Path) -> Document:
        document = self.receiver.load(source)
        return document
       


    def split(self, document: Document) -> Document:
        return self.chunker.split(document=document)