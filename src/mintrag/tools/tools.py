
from hashlib import sha256

from mintrag.models import Document




def generateChunkID(documentID: str, startIndex: int, endIndex: int) -> str:
    chunkID: str = sha256(f"{startIndex}:{documentID}:{endIndex}".encode("utf-8")).hexdigest()
    return chunkID