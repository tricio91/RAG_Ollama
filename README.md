# RAG over PDFs with Ollama, Chroma and Gradio

A small RAG app that lets you ask questions about a folder of PDFs. Everything
runs locally: Ollama serves the embedding and chat models, Chroma stores the
vectors on disk, and Gradio gives you a chat window. Nothing gets sent anywhere.

The basic flow is: you drop PDFs in a folder, run the ingest step to index them,
and then ask questions in the UI.

![AppGradio](AppGradio.gif)

## What it does

The retrieval is a bit more than a plain vector search. Before answering,
`answer.py` does three things:

1. Rewrites your question into a shorter search query (drops pronouns and filler
   that tend to throw off the vector similarity).
2. Runs two searches against Chroma (your original question and the rewritten
   one) and merges the results.
3. Asks the LLM to reorder those candidates by relevance, and only the top few
   make it into the final prompt.

The Gradio UI shows the answer on the left and the actual PDF chunks it used on
the right, so you can check where the answer came from.

If a PDF is corrupt, ingest skips it with a warning instead of crashing the
whole run.

## What you need

- Python 3.10 or newer
- [Ollama](https://ollama.com) installed and running
- The two models pulled:

  ```bash
  ollama pull nomic-embed-text
  ollama pull mistral:instruct
  ```

`nomic-embed-text` does the embeddings (768-dim vectors) and `mistral:instruct`
handles the query rewrite, rerank and final answer.

## Project layout

```
RAG_Ollama/
├── pyproject.toml            # packaging + console scripts
├── requirements.txt
├── .env.example              # copy to .env and fill in
├── src/
│   └── rag_ollama/
│       ├── config.py         # paths, model names, tuning constants
│       ├── ingest.py         # read PDFs, split, embed, index in Chroma
│       ├── answer.py         # the RAG pipeline
│       └── app.py            # Gradio UI
├── data/
│   └── knowledge-base/       # put your PDFs here
└── db/                       # Chroma storage, created on first ingest
```

Put your PDFs in `data/knowledge-base/`; `db/` fills itself the first time you
run ingest.

## Setup

Clone the repo and install it in a virtual environment:

```bash
git clone https://github.com/tricio91/RAG_Ollama.git
cd RAG_Ollama

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
```

Installing with `-e .` puts the `rag_ollama` package on your path and gives you
two commands, `rag-ingest` and `rag-app`. If you'd rather use the requirements
file, `pip install -r requirements.txt` also works, but then you run the modules
with `python -m rag_ollama.<name>`.

Then copy the example env file and adjust it if needed:

```bash
cp .env.example .env
```

```dotenv
URL_BASE_OLLAMA=http://localhost:11434
MODEL_NAME_OLLAMA_EMBEDDING=nomic-embed-text
MODEL_NAME_OLLAMA_MISTRAL=mistral:instruct
```

Finally, drop your PDFs into `data/knowledge-base/`.

## Usage

Make sure Ollama is running (in another terminal):

```bash
ollama serve
```

Index the PDFs:

```bash
rag-ingest
# or, without the console script:
python -m rag_ollama.ingest
```

This rebuilds the Chroma collection from scratch. You can tweak the chunking or
paths with flags, for example:

```bash
rag-ingest --chunk-size 1000 --chunk-overlap 250
```

Run `rag-ingest --help` to see all of them (`--knowledge-base`, `--db-path`,
`--collection`, `--chunk-size`, `--chunk-overlap`).

Then start the UI:

```bash
rag-app
# or:
python -m rag_ollama.app
```

Open http://localhost:7860 and ask away. You'll get the answer in the chat and
the PDF chunks it used on the side.

## Configuration

Everything lives in `src/rag_ollama/config.py`. The model names and the Ollama
URL come from `.env`; the rest are constants you can edit.

| Setting                       | Source      | Default                  | What it does                        |
| ----------------------------- | ----------- | ------------------------ | ----------------------------------- |
| `URL_BASE_OLLAMA`             | `.env`      | `http://localhost:11434` | Ollama server URL                   |
| `MODEL_NAME_OLLAMA_EMBEDDING` | `.env`      | `nomic-embed-text`       | Embedding model                     |
| `MODEL_NAME_OLLAMA_MISTRAL`   | `.env`      | `mistral:instruct`       | Chat model                          |
| `RETRIEVAL_K`                 | `config.py` | `10`                     | Chunks pulled per query from Chroma |
| `RERANK_POOL`                 | `config.py` | `12`                     | Max size of the merged pool         |
| `FINAL_K`                     | `config.py` | `6`                      | Chunks that reach the final prompt  |
| `DEFAULT_CHUNK_SIZE`          | `config.py` | `800`                    | Max characters per chunk            |
| `DEFAULT_CHUNK_OVERLAP`       | `config.py` | `200`                    | Overlap between chunks              |

## License

MIT.
