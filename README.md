# MintRAG

MintRAG loads local documents, indexes their text, and answers questions using
retrieval-augmented generation. Its interactive CLI uses a command registry to
present available actions and dispatch the selected command.

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)

## Install

From the repository root, synchronize the project and development dependencies:

```powershell
uv sync --group dev
```

## Run the CLI

```powershell
uv run mintrag
```

You can also start the CLI module directly:

```powershell
uv run python -m mintrag.cli.app
```

The menu currently offers:

- **Ingest a document** — load, clean, split, embed, and store a PDF or Markdown
  document in Chroma.
- **Ask a question** — retrieve and rerank relevant chunks, then generate a
  grounded answer with Gemini and show its source chunks.
- **Clear the database** — remove all indexed documents after confirmation.
- **Quit** — exit the CLI.

The full workflow is documented in [docs/dev-mintrag-v1.md](docs/dev-mintrag-v1.md).

## Command pattern

Each CLI command implements the `Command` protocol in
`src/mintrag/commands/registry.py`: it provides a `name`, a menu `title`, and an
`execute()` method. `CommandRegistry` stores commands by name and rejects
duplicate registrations. The CLI builds its menu from the registry and runs
the selected command. A command returns `False` to exit; other commands return
`True` to show the menu again.

To add a command:

1. Implement the command protocol in a module under `src/mintrag/commands/`.
2. Register an instance in `initializeCommands()` in
   `src/mintrag/commands/__init__.py`.
3. The CLI will include it in the menu automatically.

Commands that need application services should receive them through their
constructor, as the ingest command does with `IngestionEngine`.

## Ingestion

The ingestion configuration accepts `.md` and `.pdf` files. PDF files are read
with PyMuPDF; Markdown files are read as UTF-8. Unsupported extensions and
unreadable sources raise explicit MintRAG exceptions.

Default chunk settings are 1,000 characters per chunk with 150 characters of
overlap. PDF text is grouped by paragraphs, cleaned before chunking, and
split only at paragraph boundaries unless a single paragraph exceeds the
configured limit. The chunker stores each chunk's source and character offsets
on the document.

You can use the ingestion engine directly:

```python
from pathlib import Path

from mintrag.config import IngestionConfig
from mintrag.ingestion import IngestionEngine

engine = IngestionEngine(config=IngestionConfig())
document = engine.load(Path("assets") / "sample.md")
document = engine.split(document)

print(f"Created {len(document.chunks or [])} chunks")
```

Relative file paths are resolved from the current working directory.

## Project structure

```text
src/mintrag/
├── cli/          Interactive CLI
├── commands/     Command protocol, registry, and command implementations
├── config/       Ingestion and embedding configuration
├── embeddings/   Embedding and CrossEncoder ranking models
├── generation/   Gemini answer generation
├── ingestion/    Document loading and chunking workflow
├── models/       Local SentenceTransformers model assets
├── pipeline/     Ingestion, retrieval, reranking, and generation orchestration
├── ports/        Application and infrastructure protocols
├── database/     Persistent Chroma vector store
└── tools/        Document receiver and chunker
```

## License

MintRAG is licensed under the [Apache License 2.0](LICENSE).
