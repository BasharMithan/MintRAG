from lantern.exceptions import DocumentAlreadyIngestedError
from lantern.ports import VectorStore
from lantern.schemas import Document


class DocumentValidator:
    def __init__(self, store: VectorStore) -> None:
        self.store = store

    def validate(self, document: Document) -> None:
        if self.store.has(document):
            raise DocumentAlreadyIngestedError(
                f"Document has already been ingested: {document.source}"
            )
