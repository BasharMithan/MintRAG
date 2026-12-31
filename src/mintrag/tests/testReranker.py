import numpy as np

from mintrag.embeddings.reranker import CrossEncoderReranker
from mintrag.schemas import Chunk


class FakeCrossEncoder:
    def predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        return np.array([0.2, 0.9, 0.5])


def test_reranker_orders_by_cross_encoder_score() -> None:
    chunks = [
        Chunk(id=str(index), documentID="doc", text=text, source="guide.md",
              index=index, startIndex=0, endIndex=len(text))
        for index, text in enumerate(("first", "best", "middle"))
    ]
    reranker = CrossEncoderReranker(model=FakeCrossEncoder())

    ranked = reranker.rank("question", chunks, topK=2)

    assert [chunk.text for chunk in ranked] == ["best", "middle"]
