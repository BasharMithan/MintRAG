from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lantern.config import defaultModelsPath
from lantern.exceptions import EmbeddingError, InvalidQueryError
from lantern.ports import Embedder
from lantern.schemas import Document, Query

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class STEmbedder(Embedder):
    def __init__(
        self,
        modelPath: Path | str = defaultModelsPath / "all-MiniLM-L6-v2",
        model: SentenceTransformer | None = None,
    ) -> None:
        self.modelPath = modelPath
        modelPath = Path(modelPath)
        modelName = (
            str(modelPath)
            if modelPath.is_dir()
            else "sentence-transformers/all-MiniLM-L6-v2"
        )
        try:
            if model is None:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(modelName)
            self.model = model
            self.dimensions = self.model.get_embedding_dimension() or 0
        except Exception as error:
            raise EmbeddingError(f"Could not load embedding model: {modelName}") from error

    def embeddDocument(self, document: Document) -> Document:
        if document.chunks is None:
            raise EmbeddingError("Document must be split into chunks before embedding.")

        documentContent = [chunk.text for chunk in document.chunks]
        if not documentContent:
            document.embeddings = np.empty((0, self.dimensions), dtype=np.float32)
            return document

        try:
            embeddings = self.model.encode_document(documentContent)
            document.embeddings = np.asarray(embeddings, dtype=np.float32)
        except Exception as error:
            raise EmbeddingError("Could not embed document chunks.") from error
        return document


    def embeddQuery(self, query: Query) -> Query:
        if not query.text.strip():
            raise InvalidQueryError("Question must not be blank.")
        try:
            query.embeddings = np.asarray(self.model.encode_query(query.text), dtype=np.float32)
        except Exception as error:
            raise EmbeddingError("Could not embed question.") from error
        return query
