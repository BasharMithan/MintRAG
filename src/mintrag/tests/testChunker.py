from mintrag.config import IngestionConfig
from mintrag.schemas import Document
from mintrag.tools import Chunker


def test_paragraph_overlap_does_not_exceed_chunk_size() -> None:
    config = IngestionConfig(chunkSize=200, overlap=50)
    document = Document(
        documentID="document",
        source="guide.md",
        text=f"{'A' * 40}\n\n{'B' * 180}",
    )

    chunks = Chunker(config).split(document).chunks

    assert chunks is not None
    assert [len(chunk.text) for chunk in chunks] == [40, 180]
    assert all(len(chunk.text) <= config.chunkSize for chunk in chunks)


def test_duplicate_overlap_span_is_removed_and_indices_are_sequential() -> None:
    config = IngestionConfig(chunkSize=1000, overlap=150)
    document = Document(
        documentID="document",
        source="guide.md",
        text=f"A\n\n{'B' * 1100}\n\n{'C' * 999}",
    )

    chunks = Chunker(config).split(document).chunks

    assert chunks is not None
    assert sum(chunk.text == "A" for chunk in chunks) == 1
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
