from pathlib import Path

from sentence_transformers import SentenceTransformer


def main() -> None:
    modelPath = Path(__file__).resolve().parents[1] / "models" / "all-MiniLM-L6-v2"
    # modelPath.parent.mkdir(parents=True, exist_ok=True)

    # model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    model = SentenceTransformer(str(modelPath))
    # model.save(str(modelPath))

    embedding = model.encode("This is a test sentence.")

    print(embedding)


if __name__ == "__main__":
    main()
