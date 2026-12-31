import numpy as np
import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings, PersistentClient

from mintrag.database import Chroma
from mintrag.exceptions import (
    DocumentAlreadyIngestedError,
    EmptyDocumentError,
    InvalidQueryError,
    UnsupportedDocumentTypeError,
)
from mintrag.pipeline import MintRAGPipeline
from mintrag.schemas import Chunk, Document, Query


class FakeEmbedder:
    dimensions = 3

    def embeddDocument(self, document: Document) -> Document:
        document.embeddings = np.tile(
            np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
            (len(document.chunks or []), 1),
        )
        return document

    def embeddQuery(self, query: Query) -> Query:
        query.embeddings = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        return query


class FakeReranker:
    def rank(self, query: str, chunks: list[Chunk], topK: int) -> list[Chunk]:
        return chunks[:topK]


class FakeGenerator:
    def __init__(self) -> None:
        self.prompt = ""

    def generate(self, prompt: str) -> str:
        self.prompt = prompt
        return "MintRAG uses the indexed source. [1]"


class LanternDisabled(EmbeddingFunction):
    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return "lantern-disabled"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> LanternDisabled:
        return LanternDisabled()

    def __call__(self, input: Documents) -> Embeddings:
        return [np.array([0.0], dtype=np.float32) for _ in input]


class FakeStore:
    def __init__(self) -> None:
        self.documents: list[Document] = []
        self.chunks: list[Chunk] = []

    def add(self, document: Document) -> None:
        self.documents.append(document)
        self.chunks.extend(document.chunks or [])

    def has(self, document: Document) -> bool:
        return any(stored.documentID == document.documentID for stored in self.documents)

    def clear(self) -> None:
        self.documents.clear()
        self.chunks.clear()

    def search(self, query: Query) -> list[Chunk]:
        return self.chunks

    def count(self) -> int:
        return len(self.documents)


def test_ingest_and_question_answer_pipeline(tmp_path) -> None:
    source = tmp_path / "guide.md"
    source.write_text("MintRAG stores source passages for later question answering.", encoding="utf-8")
    store = Chroma(path=tmp_path / "chroma", topK=10)
    generator = FakeGenerator()
    pipeline = MintRAGPipeline(
        embedder=FakeEmbedder(),
        store=store,
        reranker=FakeReranker(),
        generator=generator,
    )

    document = pipeline.ingest(source)
    answer = pipeline.ask("What does MintRAG store?")

    with pytest.raises(DocumentAlreadyIngestedError):
        pipeline.ingest(source)

    assert len(document.chunks or []) == 1
    assert store.count() == 1
    assert answer.text == "MintRAG uses the indexed source. [1]"
    assert answer.sources[0].source == str(source.resolve())
    assert "MintRAG stores source passages" in generator.prompt


def test_current_store_opens_legacy_lantern_documents_collection(tmp_path) -> None:
    path = tmp_path / "chroma"
    client = PersistentClient(path=str(path))
    client.get_or_create_collection(
        "documents", embedding_function=LanternDisabled())

    store = Chroma(path=path)

    assert store.docs.count() == 0


def test_ingestion_rejects_documents_without_extractable_text(tmp_path) -> None:
    source = tmp_path / "empty.md"
    source.write_text("", encoding="utf-8")
    pipeline = MintRAGPipeline(
        embedder=FakeEmbedder(),
        store=FakeStore(),
    )

    with pytest.raises(EmptyDocumentError):
        pipeline.ingest(source)


def test_blank_question_is_rejected_before_embedding(tmp_path) -> None:
    pipeline = MintRAGPipeline(
        embedder=FakeEmbedder(),
        store=FakeStore(),
    )

    with pytest.raises(InvalidQueryError):
        pipeline.ask("   ")


def test_pipeline_clear_removes_indexed_documents(tmp_path) -> None:
    source = tmp_path / "guide.md"
    source.write_text("MintRAG stores source passages.", encoding="utf-8")
    store = FakeStore()
    pipeline = MintRAGPipeline(embedder=FakeEmbedder(), store=store)

    pipeline.ingest(source)
    pipeline.clear()

    assert store.documents == []
    assert store.chunks == []


def test_loader_reports_unsupported_and_missing_sources(tmp_path) -> None:
    unsupported = tmp_path / "notes.txt"
    unsupported.write_text("content", encoding="utf-8")
    pipeline = MintRAGPipeline(
        embedder=FakeEmbedder(),
        store=FakeStore(),
    )

    with pytest.raises(UnsupportedDocumentTypeError):
        pipeline.ingestion.load(unsupported)
    with pytest.raises(FileNotFoundError):
        pipeline.ingestion.load(tmp_path / "missing.md")
