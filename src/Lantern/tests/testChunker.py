from lantern.config import IngestionConfig
from lantern.schemas import Document
from lantern.tools import Chunker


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
