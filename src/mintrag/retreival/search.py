from mintrag.ports import VectorStore
from mintrag.schemas import Chunk, Query


class KeywordSearcher:
    def __init__(self, store: VectorStore, topK: int = 5) -> None:
        self.store = store
        self.topK = topK




    def search(self, keyword: str) -> list[Chunk]:
        """Search the vector database for a specific keyword."""
        if not keyword.strip() or self.topK <= 0:
            return []
        return self.store.keywordSearch(keyword)[:self.topK]



class SemanticSearch:
    def __init__(self, store: VectorStore, topK: int = 5) -> None:
        self.store = store
        self.topK = topK


    def search(self, query: Query) -> list[Chunk]:
        if self.topK <= 0:
            return []
        return self.store.search(query)[:self.topK]