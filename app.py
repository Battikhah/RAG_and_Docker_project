import html
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from ingestion_pipeline import create_embeddings, load_files, chunk_files
from init_vector_store import init_qdrant
from retrieval_pipeline import embed_query, search_vector_store


load_dotenv()

DOCS_DIR = os.getenv("DOCS_DIR", "docs")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "company_docs")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_SIZE = int(os.getenv("OPENAI_EMBEDDING_SIZE", "1536"))
LLM_MODEL = os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini")
HOST = os.getenv("APP_HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))


def get_vector_store():
    return init_qdrant(
        EMBEDDING_MODEL=EMBEDDING_MODEL,
        COLLECTION_NAME=COLLECTION_NAME,
        EMBEDDING_SIZE=EMBEDDING_SIZE,
    )


def ingest_docs():
    documents = load_files(DOCS_DIR)
    chunks = chunk_files(documents)
    vector_store = get_vector_store()
    create_embeddings(chunks, vector_store)
    return f"Ingestion complete. Loaded {len(documents)} files and stored {len(chunks)} chunks."


def retrieve_docs(query, top_k):
    vector_store = get_vector_store()
    query_embedding = embed_query(query, embedding_model=EMBEDDING_MODEL)
    return search_vector_store(query_embedding, vector_store, top_k=top_k)


def build_context(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def generate_answer(query, docs):
    context = build_context(docs)
    if not context:
        return "No relevant context was found."

    prompt = (
        "You are a helpful RAG assistant. Answer the question using only the context. "
        "If the answer is not in the context, say you do not know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )
    response = ChatOpenAI(model=LLM_MODEL, temperature=0.2).invoke(prompt)
    return response.content


def render_page(message="", query="", answer="", docs=None, error=""):
    docs = docs or []
    context_html = ""
    for index, doc in enumerate(docs, 1):
        source = html.escape(doc.metadata.get("source", "unknown source"))
        content = html.escape(doc.page_content)
        context_html += f"""
        <details class="context-item" open>
            <summary>Document {index}: {source}</summary>
            <pre>{content}</pre>
        </details>
        """

    if not context_html:
        context_html = '<p class="muted">No retrieved context yet.</p>'

    message_html = f'<div class="notice">{html.escape(message)}</div>' if message else ""
    error_html = f'<div class="error">{html.escape(error)}</div>' if error else ""
    answer_html = f"<pre>{html.escape(answer)}</pre>" if answer else '<p class="muted">No answer generated yet.</p>'

    return f"""<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>RAG Assistant</title>
    <style>
        :root {{
            color-scheme: light;
            --bg: #f7f8fa;
            --panel: #ffffff;
            --text: #1f2933;
            --muted: #677489;
            --border: #d9dee8;
            --primary: #2563eb;
            --primary-dark: #1d4ed8;
            --error: #b42318;
            --success: #067647;
        }}
        * {{ box-sizing: border-box; }}
        body {{
            margin: 0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            background: var(--bg);
            color: var(--text);
        }}
        main {{
            width: min(1040px, calc(100vw - 32px));
            margin: 32px auto;
            display: grid;
            gap: 16px;
        }}
        header {{
            display: flex;
            align-items: end;
            justify-content: space-between;
            gap: 16px;
            border-bottom: 1px solid var(--border);
            padding-bottom: 16px;
        }}
        h1, h2 {{ margin: 0; }}
        h1 {{ font-size: 28px; }}
        h2 {{ font-size: 18px; }}
        .meta {{ color: var(--muted); font-size: 14px; }}
        section {{
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 18px;
        }}
        form {{ display: grid; gap: 12px; }}
        label {{ font-weight: 650; }}
        textarea, input {{
            width: 100%;
            border: 1px solid var(--border);
            border-radius: 6px;
            padding: 10px 12px;
            font: inherit;
            background: #fff;
        }}
        textarea {{ min-height: 96px; resize: vertical; }}
        .row {{
            display: grid;
            grid-template-columns: 1fr 140px;
            gap: 12px;
            align-items: end;
        }}
        .actions {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
        }}
        button {{
            border: 0;
            border-radius: 6px;
            padding: 10px 14px;
            font: inherit;
            font-weight: 700;
            cursor: pointer;
            background: var(--primary);
            color: white;
        }}
        button.secondary {{
            background: #334155;
        }}
        button:hover {{ background: var(--primary-dark); }}
        button.secondary:hover {{ background: #1f2937; }}
        .notice, .error {{
            border-radius: 6px;
            padding: 10px 12px;
            font-weight: 650;
        }}
        .notice {{
            background: #ecfdf3;
            color: var(--success);
            border: 1px solid #abefc6;
        }}
        .error {{
            background: #fef3f2;
            color: var(--error);
            border: 1px solid #fecdca;
        }}
        pre {{
            white-space: pre-wrap;
            overflow-wrap: anywhere;
            margin: 10px 0 0;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 13px;
            line-height: 1.5;
        }}
        .grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
        }}
        .context-item {{
            border-top: 1px solid var(--border);
            padding: 12px 0;
        }}
        .context-item:first-child {{ border-top: 0; padding-top: 0; }}
        summary {{ cursor: pointer; font-weight: 700; }}
        .muted {{ color: var(--muted); }}
        @media (max-width: 760px) {{
            header, .row, .grid {{ grid-template-columns: 1fr; display: grid; }}
        }}
    </style>
</head>
<body>
    <main>
        <header>
            <div>
                <h1>RAG Assistant</h1>
                <div class="meta">Collection: {html.escape(COLLECTION_NAME)} | Docs: {html.escape(DOCS_DIR)}</div>
            </div>
            <form method="post">
                <button class="secondary" name="action" value="ingest">Run Ingestion</button>
            </form>
        </header>

        {message_html}
        {error_html}

        <section>
            <h2>Ask A Question</h2>
            <form method="post">
                <label for="query">Question</label>
                <textarea id="query" name="query" placeholder="Ask about Nvidia, Microsoft, Tesla, SpaceX, or Google...">{html.escape(query)}</textarea>
                <div class="row">
                    <div>
                        <label for="top_k">Retrieved documents</label>
                        <input id="top_k" name="top_k" type="number" min="1" max="10" value="5">
                    </div>
                    <div class="actions">
                        <button name="action" value="ask">Ask</button>
                        <button class="secondary" name="action" value="retrieve">Retrieve</button>
                    </div>
                </div>
            </form>
        </section>

        <div class="grid">
            <section>
                <h2>Answer</h2>
                {answer_html}
            </section>
            <section>
                <h2>Retrieved Context</h2>
                {context_html}
            </section>
        </div>
    </main>
</body>
</html>"""


class AppHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.respond(render_page())

    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length).decode("utf-8")
        form = parse_qs(body)

        action = form.get("action", [""])[0]
        query = form.get("query", [""])[0].strip()
        top_k = int(form.get("top_k", ["5"])[0] or 5)

        try:
            if action == "ingest":
                message = ingest_docs()
                page = render_page(message=message)
            elif action == "retrieve":
                if not query:
                    raise ValueError("Enter a question before retrieving context.")
                docs = retrieve_docs(query, top_k=top_k)
                page = render_page(query=query, docs=docs)
            elif action == "ask":
                if not query:
                    raise ValueError("Enter a question before asking the assistant.")
                docs = retrieve_docs(query, top_k=top_k)
                answer = generate_answer(query, docs)
                page = render_page(query=query, answer=answer, docs=docs)
            else:
                page = render_page(error="Unknown action.")
        except Exception as exc:
            page = render_page(query=query, error=str(exc))

        self.respond(page)

    def respond(self, page):
        encoded = page.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def main():
    server = ThreadingHTTPServer((HOST, PORT), AppHandler)
    print(f"RAG app running at http://localhost:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
