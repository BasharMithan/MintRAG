import numpy as np
from pydantic import BaseModel, ConfigDict


class Chunk(BaseModel):
    id: str
    documentID: str
    text: str
    source: str
    index: int
    startIndex: int
    endIndex: int



class Document(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    documentID: str
    text: str
    source: str

    chunks: list[Chunk] | None = None
    embeddings: np.ndarray | None = None




class Query(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    text: str
    embeddings: np.ndarray | None = None


class Answer(BaseModel):
    text: str
    sources: list[Chunk]



class QuestionAnswersPair(BaseModel):
    question: str
    answers: list[list[str]]
    sources: list[str]



class FathomsDataset(BaseModel):
    pairs: list[QuestionAnswersPair]