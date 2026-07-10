"""RAG over the Chroma index built by ingest.py.

Pipeline:
    rewrite -> two semantic searches -> merge -> LLM rerank -> final answer
"""

import logging
import time

from pydantic import BaseModel, Field
from tenacity import before_sleep_log, retry, stop_after_attempt, wait_exponential

from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings

from rag_ollama import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# Bounded retries — without stop=, tenacity loops forever on transient errors.
wait = wait_exponential(multiplier=1, min=2, max=30)
stop = stop_after_attempt(3)
before_sleep = before_sleep_log(log, logging.WARNING)

# --- models + vectorstore ---

embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL, base_url=config.OLLAMA_BASE_URL)
llm = ChatOllama(model=config.CHAT_MODEL, base_url=config.OLLAMA_BASE_URL, temperature=0.1)

vectorstore = Chroma(
    collection_name=config.COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=config.DB_PATH,
)


SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant answering questions about the company knowledge base.
Your answer will be evaluated for accuracy, relevance and completeness, so make sure it only answers the question and fully answers it.
If the answer is not contained in the provided context, say so honestly.
For context, here are specific extracts from the Knowledge Base that might be directly relevant to the user's question:
{context}

With this context, please answer the user's question. Be accurate, relevant and complete.
"""


@retry(wait=wait, stop=stop, before_sleep=before_sleep, reraise=True)
def rewrite_query(question, history=None):
    """Turn a conversational question into a short, search-friendly query."""
    history = history or []
    prompt = f"""
You are about to search a knowledge base to answer a user's question.
Rewrite the user's question as a short, specific search query (under 15 words).
Keep technical terms verbatim. Reply with ONLY the rewritten query, nothing else.

Conversation so far:
{history}

User question:
{question}
"""
    response = llm.invoke(prompt)
    return response.content.strip().strip('"').strip("'").lstrip("Query:").strip()


def fetch_context_unranked(question):
    return vectorstore.similarity_search(question, k=config.RETRIEVAL_K)


def merge_chunks(chunks, extra):
    """Union of two chunk lists, deduped by exact text match."""
    merged = list(chunks)
    seen = {c.page_content for c in chunks}
    for c in extra:
        if c.page_content not in seen:
            merged.append(c)
            seen.add(c.page_content)
    return merged


class RankOrder(BaseModel):
    order: list[int] = Field(
        description="Chunk ids ordered from most relevant to least relevant."
    )


@retry(wait=wait, stop=stop, before_sleep=before_sleep, reraise=True)
def rerank(question, chunks):
    """Have the LLM reorder candidates by true relevance."""
    if len(chunks) <= 1:
        return chunks

    structured_llm = llm.with_structured_output(RankOrder)
    listing = "\n\n".join(
        f"# CHUNK ID {i + 1}:\n{c.page_content}" for i, c in enumerate(chunks)
    )
    prompt = f"""
You are a document re-ranker.
You are provided with a question and a list of relevant chunks of text from a query of a knowledge base.
The chunks are provided in the order they were retrieved; this should be approximately ordered by relevance, but you may be able to improve on that.
You must rank order the provided chunks by relevance to the question, with the most relevant chunk first.
Include every chunk id exactly once, reranked. Reply only with the structured order.

Question:
{question}

Chunks:
{listing}
"""
    try:
        result = structured_llm.invoke(prompt)
        order = [i for i in result.order if 1 <= i <= len(chunks)]
        # If the model dropped any ids, tack them on at the end
        missing = [i for i in range(1, len(chunks) + 1) if i not in order]
        order = order + missing
        return [chunks[i - 1] for i in order]
    except Exception as exc:
        log.warning("Rerank failed (%s); keeping original order.", exc)
        return chunks


def fetch_context(original_question):
    """Run the full retrieval pipeline and return the top FINAL_K chunks."""
    t0 = time.time()
    rewritten = rewrite_query(original_question)
    log.info("Rewritten query (%.1fs): %r", time.time() - t0, rewritten)

    t1 = time.time()
    chunks = merge_chunks(
        fetch_context_unranked(original_question),
        fetch_context_unranked(rewritten),
    )
    log.info("Retrieved %d unique chunks (%.1fs)", len(chunks), time.time() - t1)

    t2 = time.time()
    reranked = rerank(original_question, chunks[:config.RERANK_POOL])
    log.info("Reranked top %d (%.1fs)", len(reranked), time.time() - t2)
    return reranked[:config.FINAL_K]


def make_rag_messages(question, history, chunks):
    context = "\n\n".join(
        f"Extract from {c.metadata.get('source', 'unknown')}:\n{c.page_content}"
        for c in chunks
    )
    return (
        [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
        + list(history)
        + [{"role": "user", "content": question}]
    )


@retry(wait=wait, stop=stop, before_sleep=before_sleep, reraise=True)
def answer_question(question: str, history: list[dict] = None) -> tuple[str, list]:
    """Return (answer, retrieved_chunks) for a question, given prior chat history."""
    history = history or []
    chunks = fetch_context(question)
    t = time.time()
    response = llm.invoke(make_rag_messages(question, history, chunks))
    log.info("Final answer generated (%.1fs)", time.time() - t)
    return response.content, chunks
