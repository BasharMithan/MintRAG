from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from mintrag.config import defaultModelsPath
from mintrag.exceptions import RankingError
from mintrag.ports import Ranker
from mintrag.schemas import Chunk

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


class CrossEncoderReranker(Ranker):
    modelName = "cross-encoder/ms-marco-MiniLM-L6-v2"

    def __init__(
        self,
        modelPath: Path | str = defaultModelsPath / "ms-marco-MiniLM-L6-v2",
        model: CrossEncoder | None = None,
    ) -> None:
        modelPath = Path(modelPath)
        modelSource = str(modelPath) if modelPath.is_dir() else self.modelName
        try:
            if model is None:
                from sentence_transformers import CrossEncoder

                model = CrossEncoder(modelSource)
            self.model = model
        except Exception as error:
            raise RankingError(f"Could not load ranking model: {modelSource}") from error

    def rank(self, query: str, chunks: list[Chunk], topK: int = 5) -> list[Chunk]:
        if topK <= 0 or not chunks:
            return []

        try:
            scores = self.model.predict([(query, chunk.text) for chunk in chunks])
            if len(scores) != len(chunks):
                raise RankingError("Ranking model returned a different number of scores.")
        except RankingError:
            raise
        except Exception as error:
            raise RankingError("Could not rank retrieved document chunks.") from error

        ranked = sorted(
            enumerate(chunks),
            key=lambda item: (float(scores[item[0]]), -item[0]),
            reverse=True,
        )
        return [chunk for _, chunk in ranked[:topK]]
