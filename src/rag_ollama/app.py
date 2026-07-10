"""Minimal Gradio chat UI for the RAG pipeline in answer.py.

Two-pane layout: chat on the left, the sources used for the last answer on the
right so you can sanity-check what the retriever pulled.

Run it as a module from the project root:

    python -m rag_ollama.app
"""

import logging
import traceback

import gradio as gr

from rag_ollama.answer import answer_question

log = logging.getLogger(__name__)


def extract_text(content):
    """Flatten a Gradio message content into a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return str(content)


def normalize_history(history):
    """Turn a Gradio chat history into the [{role, content: str}] format answer.py expects."""
    return [
        {"role": msg["role"], "content": extract_text(msg["content"])}
        for msg in (history or [])
        if msg.get("role") in ("user", "assistant")
    ]


def format_sources(chunks):
    """Render retrieved chunks as a markdown list (source + page + short preview)."""
    if not chunks:
        return "_No sources retrieved yet._"

    lines = ["### Sources used in the last answer\n"]
    for i, chunk in enumerate(chunks, 1):
        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page")
        header = f"**{i}. {source}**" + (f" — p. {page}" if page is not None else "")
        preview = chunk.page_content.strip().replace("\n", " ")
        if len(preview) > 300:
            preview = preview[:300] + "…"
        lines.append(f"{header}\n\n> {preview}\n")
    return "\n".join(lines)


# --- Two-step submit flow ---------------------------------------------------
# Step 1 paints the user's message + a "thinking" placeholder immediately so
# the UI feels responsive. Step 2 runs the (slow) RAG pipeline and swaps the
# placeholder for the real answer. Without the two-step split, the user stares
# at an empty box for 30-60 s wondering if anything is happening.

def add_user_message(message, history):
    if not message or not message.strip():
        return history, message, gr.update()
    history = list(history or [])
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": "_Thinking…_"})
    return history, "", "_Retrieving and reasoning…_"


def generate_answer(history):
    if not history or len(history) < 2:
        return history, "_No sources retrieved yet._"

    question = extract_text(history[-2]["content"])
    prior = normalize_history(history[:-2])  # everything before the current turn

    try:
        answer, chunks = answer_question(question, history=prior)
    except Exception as exc:
        # Surface the traceback in the chat itself — much easier to debug than
        # a silent failure where the placeholder just never updates.
        log.exception("answer_question failed")
        history[-1] = {
            "role": "assistant",
            "content": f"**Error:** {exc}\n\n```\n{traceback.format_exc()}\n```",
        }
        return history, "_Error during retrieval — see chat for details._"

    history[-1] = {"role": "assistant", "content": answer}
    return history, format_sources(chunks)


def build_demo():
    """Assemble and return the Gradio Blocks app."""
    with gr.Blocks(title="Knowledge Base RAG") as demo:
        gr.Markdown("# Knowledge Base RAG\nAsk questions about the ingested knowledge base.")

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(height=520, label="Chat")
                msg = gr.Textbox(
                    placeholder="Ask a question about the knowledge base…",
                    show_label=False,
                    autofocus=True,
                )
                with gr.Row():
                    send_btn = gr.Button("Send", variant="primary")
                    clear_btn = gr.Button("Clear")
            with gr.Column(scale=2):
                sources = gr.Markdown("_No sources retrieved yet._")

        # Send button and Enter key both wire through the same two-step flow.
        for trigger in (send_btn.click, msg.submit):
            trigger(add_user_message, [msg, chatbot], [chatbot, msg, sources]) \
                .then(generate_answer, chatbot, [chatbot, sources])

        clear_btn.click(lambda: ([], "_No sources retrieved yet._"), None, [chatbot, sources])

    return demo


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    demo = build_demo()
    # 0.0.0.0 so it's reachable from the Windows browser when running inside WSL2.
    demo.launch(theme=gr.themes.Soft(), server_name="0.0.0.0")


if __name__ == "__main__":
    main()
