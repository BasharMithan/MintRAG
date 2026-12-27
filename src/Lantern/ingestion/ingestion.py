"""Loads the document files, chunks them and build a Document object out of the document."""
from pathlib import Path

from lantern.config import IngestionConfig
from lantern.ports import Ingestion
from lantern.schemas import Document
from lantern.tools import Chunker, Receiver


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