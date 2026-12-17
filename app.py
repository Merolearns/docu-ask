"""Web UI for docu-ask: upload documents, ask questions, inspect sources."""

import os

from flask import Flask, jsonify, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from rag import RAGIndex, load_documents
from answer import answer_question

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")
ALLOWED_EXTS = {".txt", ".md"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB per upload

index = RAGIndex()


def _seed_sample_docs():
    """First run: copy the sample docs into docs/ so the UI works out of
    the box. Skipped as soon as the user has uploaded anything."""
    os.makedirs(DOCS_DIR, exist_ok=True)
    if os.listdir(DOCS_DIR):
        return
    sample_dir = os.path.join(BASE_DIR, "sample_docs")
    if not os.path.isdir(sample_dir):
        return
    for fname in os.listdir(sample_dir):
        if not fname.lower().endswith((".txt", ".md")):
            continue
        dst = os.path.join(DOCS_DIR, fname)
        if os.path.exists(dst):
            continue
        with open(os.path.join(sample_dir, fname), encoding="utf-8") as fsrc, \
             open(dst, "w", encoding="utf-8") as fdst:
            fdst.write(fsrc.read())


def rebuild_index():
    index.build(load_documents(DOCS_DIR))


_seed_sample_docs()
rebuild_index()


@app.route("/", methods=["GET", "POST"])
def ask_page():
    answer = None
    hits = []
    used_llm = False
    question = ""
    if request.method == "POST":
        question = request.form.get("question", "").strip()
        if question:
            hits = index.retrieve(question, k=5)
            answer, used_llm = answer_question(question, hits)
    return render_template("index.html", question=question, answer=answer,
                           hits=hits, used_llm=used_llm)


@app.route("/upload", methods=["GET", "POST"])
def upload():
    msg = None
    if request.method == "POST":
        f = request.files.get("file")
        if not f or not f.filename:
            msg = "Pick a file first."
        else:
            ext = os.path.splitext(f.filename)[1].lower()
            if ext not in ALLOWED_EXTS:
                msg = "Only .txt and .md files."
            else:
                name = secure_filename(f.filename)
                if os.path.splitext(name)[1].lower() != ext:
                    # secure_filename strips non-ascii, so "日本語.md" would
                    # land as a bare "md" that load_documents skips silently
                    msg = "Rename the file using plain letters and numbers first."
                else:
                    content = f.read()
                    if not content.strip():
                        # an empty (or whitespace-only) file indexes zero
                        # chunks and shows up as a 0-word doc - refuse it
                        msg = "That file is empty."
                    else:
                        try:
                            content.decode("utf-8")
                        except UnicodeDecodeError:
                            # load_documents skips undecodable files, so it
                            # would never show up or be searchable - refuse it
                            msg = "That file isn't plain UTF-8 text."
                        else:
                            dest = os.path.join(DOCS_DIR, name)
                            if os.path.exists(dest):
                                # re-uploading the same name would silently
                                # replace the existing document - refuse it
                                # and let the user delete or rename first
                                msg = ("A document with that name already exists. "
                                       "Delete it first, or rename the file.")
                            else:
                                os.makedirs(DOCS_DIR, exist_ok=True)
                                with open(dest, "wb") as out:
                                    out.write(content)
                                rebuild_index()  # new doc -> fresh index
                                return redirect(url_for("documents"))
    return render_template("upload.html", msg=msg)


@app.errorhandler(413)
def too_large(_err):
    # Flask's bare 413 page says nothing useful - send the user back
    # to the upload form with a plain-English explanation instead
    msg = "That file is over the 5 MB limit. Split it into smaller files."
    return render_template("upload.html", msg=msg), 413


@app.route("/documents")
def documents():
    docs = load_documents(DOCS_DIR)
    info = [{"name": n, "words": len(t.split())} for n, t in docs]
    return render_template("documents.html", docs=info)


@app.route("/documents/<name>/delete", methods=["POST"])
def delete_document(name):
    # only a real indexed doc can be deleted - the name must be a
    # bare filename with a .txt/.md extension, so a crafted name can
    # never reach anything outside docs/. Uploads are renamed by
    # secure_filename on the way in, but a file dropped into docs/
    # by hand keeps its real name ("my notes.md") and must still be
    # deletable from the page that lists it
    if name != os.path.basename(name) or \
            os.path.splitext(name)[1].lower() not in ALLOWED_EXTS:
        return "No such document.", 404
    path = os.path.join(DOCS_DIR, name)
    if os.path.dirname(os.path.abspath(path)) != os.path.abspath(DOCS_DIR):
        return "No such document.", 404
    if not os.path.isfile(path):
        return "No such document.", 404
    os.remove(path)
    rebuild_index()  # a deleted doc must stop answering questions
    return redirect(url_for("documents"))


@app.route("/api/ask", methods=["POST"])
def api_ask():
    """JSON API: POST {"question": "...", "k": 5} -> answer + sources."""
    data = request.get_json(force=True, silent=True) or {}
    if not isinstance(data, dict):
        # a valid JSON body that isn't an object ("[1, 2]", '"hi"', "42")
        # has no .get - say so plainly instead of 500ing
        return jsonify({"error": "expected a JSON object"}), 400
    raw_question = data.get("question", "")
    if not isinstance(raw_question, str):
        # str() used to coerce null -> "None", 42 -> "42" and a list ->
        # "['widget', ...]", so garbage JSON types searched as queries
        # and returned 200 instead of a plain 400
        return jsonify({"error": "question must be a string"}), 400
    question = raw_question.strip()
    if not question:
        return jsonify({"error": "question is required"}), 400
    raw_k = data.get("k", 5)
    if isinstance(raw_k, bool) or not isinstance(raw_k, int):
        # int() used to coerce true -> 1 and 2.7 -> 2, and int(inf)
        # (JSON 1e400) raised OverflowError past the except clause -> 500
        return jsonify({"error": "k must be an integer"}), 400
    k = raw_k
    if k < 1:
        return jsonify({"error": "k must be at least 1"}), 400
    hits = index.retrieve(question, k=k)
    answer, used_llm = answer_question(question, hits)
    return jsonify({
        "answer": answer,
        "used_llm": used_llm,
        "sources": [
            {"doc": h["doc_name"], "chunk": h["chunk_id"],
             "score": round(h["score"], 4)}
            for h in hits
        ],
    })


if __name__ == "__main__":
    app.run(debug=True)
