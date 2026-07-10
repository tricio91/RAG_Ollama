"""Ingest PDFs into a Chroma vectorstore.

Walks the knowledge base directory, loads every PDF page, splits the text into
overlapping chunks, embeds them with a local Ollama model and persists the
collection on disk so answer.py can query it later.

Run it as a module from the project root:

    python -m rag_ollama.ingest
    python -m rag_ollama.ingest --chunk-size 1000 --chunk-overlap 250
"""

import argparse
import logging
import sys
from pathlib import Path

from tqdm import tqdm

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from rag_ollama import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL, base_url=config.OLLAMA_BASE_URL)


def validate_knowledge_base(path):
    """Fail fast with a clear message before we waste time on missing inputs."""
    if not path.exists():
        sys.exit(f"Knowledge base path does not exist: {path}")
    if not path.is_dir():
        sys.exit(f"Knowledge base path is not a directory: {path}")
    if not any(path.rglob("*.pdf")):
        sys.exit(f"No PDF files found under: {path}")


def fetch_documents(knowledge_base_path):
    """Load every PDF under the KB. Each page becomes one langchain Document."""
    documents = []

    for pdf_path in knowledge_base_path.rglob("*.pdf"):
        try:
            loaded = PyPDFLoader(str(pdf_path)).load()
        except Exception as exc:
            # Don't abort the whole ingest just because one PDF is broken.
            log.warning("Skipping %s: %s", pdf_path.name, exc)
            continue
        # Tag each page with the subfolder it came from, so we can later filter
        # answers by topic if we want to (e.g. metadata.type == "manuals").
        parent = pdf_path.parent
        doc_type = parent.name if parent != knowledge_base_path else "root"
        for doc in loaded:
            doc.metadata["type"] = doc_type
            documents.append(doc)

    log.info("Loaded %d pages from PDFs", len(documents))
    return documents


def split_documents(documents, chunk_size, chunk_overlap):
    """Cut documents into overlapping chunks — overlap softens boundary cuts."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    log.info("Generated %d chunks", len(chunks))
    return chunks


def create_embeddings(chunks, db_path, collection_name):
    """Embed and persist the chunks, replacing the collection if it existed."""
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=db_path,
    )
    # We always rebuild from scratch — simpler than tracking deltas.
    vectorstore.reset_collection()

    for i in tqdm(range(0, len(chunks), config.BATCH_SIZE), desc="Embedding"):
        vectorstore.add_documents(chunks[i:i + config.BATCH_SIZE])

    log.info("Vectorstore created with %d documents", len(vectorstore.get()["ids"]))


def parse_args():
    parser = argparse.ArgumentParser(description="Ingest a knowledge base into a Chroma vectorstore.")
    parser.add_argument("--knowledge-base", type=Path, default=config.KNOWLEDGE_BASE_PATH,
                        help="Root folder containing the documents to ingest.")
    parser.add_argument("--db-path", type=str, default=config.DB_PATH,
                        help="Folder where the Chroma database is persisted.")
    parser.add_argument("--collection", type=str, default=config.COLLECTION_NAME,
                        help="Name of the Chroma collection.")
    parser.add_argument("--chunk-size", type=int, default=config.DEFAULT_CHUNK_SIZE,
                        help="Max characters per chunk after splitting.")
    parser.add_argument("--chunk-overlap", type=int, default=config.DEFAULT_CHUNK_OVERLAP,
                        help="Character overlap between consecutive chunks.")
    return parser.parse_args()


def main():
    args = parse_args()
    validate_knowledge_base(args.knowledge_base)
    documents = fetch_documents(args.knowledge_base)
    chunks = split_documents(documents, args.chunk_size, args.chunk_overlap)
    create_embeddings(chunks, args.db_path, args.collection)
    log.info("Ingestion complete")


if __name__ == "__main__":
    main()
