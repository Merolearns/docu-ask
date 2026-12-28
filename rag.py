"""Chunking + TF-IDF retrieval for docu-ask.

Nothing fancy: word-window chunking and scikit-learn TF-IDF with cosine
similarity. Plenty for a small personal doc collection, and the retrieve()
signature stays the same if I ever swap in embeddings.
"""

import os
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_documents(docs_dir):
    """Read every .txt/.md file in docs_dir -> [(name, text), ...]."""
    docs = []
    if not os.path.isdir(docs_dir):
        return docs
    for fname in sorted(os.listdir(docs_dir)):
        if not fname.lower().endswith((".txt", ".md")):
            continue
        path = os.path.join(docs_dir, fname)
        try:
            with open(path, encoding="utf-8") as f:
                docs.append((fname, f.read()))
        except (OSError, UnicodeDecodeError):
            # skip unreadable files instead of blowing up the whole index
            continue
    return docs


def _check_window(chunk_words, overlap):
    # a non-positive window made chunk_text return [] (the document
    # silently vanished from the index), a negative overlap skipped
    # words between chunks, and overlap >= chunk_words pinned the
    # step at 1 - fail loudly instead of indexing garbage
    # a float/nan window passed these comparisons then crashed inside
    # range() with a TypeError, and True silently meant a 1-word window
    if isinstance(chunk_words, bool) or isinstance(overlap, bool) \
            or not isinstance(chunk_words, int) \
            or not isinstance(overlap, int):
        raise ValueError("chunk_words and overlap must be integers")
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if overlap < 0:
        raise ValueError("overlap must not be negative")
    if overlap >= chunk_words:
        raise ValueError("overlap must be smaller than chunk_words")


def chunk_text(text, doc_name, chunk_words=150, overlap=30):
    """Split text into overlapping word-window chunks.

    Returns a list of dicts: {doc_name, chunk_id, text}.
    """
    _check_window(chunk_words, overlap)
    words = text.split()
    chunks = []
    if not words:
        return chunks
    step = max(chunk_words - overlap, 1)
    idx = 0
    for start in range(0, len(words), step):
        piece = words[start:start + chunk_words]
        if not piece:
            break
        chunks.append({
            "doc_name": doc_name,
            "chunk_id": idx,
            "text": " ".join(piece),
        })
        idx += 1
        if start + chunk_words >= len(words):
            break
    return chunks


class RAGIndex:
    """TF-IDF index over document chunks with cosine-similarity retrieval."""

    def __init__(self, chunk_words=150, overlap=30):
        _check_window(chunk_words, overlap)
        self.chunk_words = chunk_words
        self.overlap = overlap
        # one tuple, swapped in a single assignment: a retrieve() that
        # lands mid-build sees the whole old index or the whole new one,
        # never new chunks with an unfitted vectorizer
        self._state = ([], None, None)

    @property
    def chunks(self):
        return self._state[0]

    @chunks.setter
    def chunks(self, value):
        _, vectorizer, matrix = self._state
        self._state = (value, vectorizer, matrix)

    @property
    def vectorizer(self):
        return self._state[1]

    @vectorizer.setter
    def vectorizer(self, value):
        chunks, _, matrix = self._state
        self._state = (chunks, value, matrix)

    @property
    def matrix(self):
        return self._state[2]

    @matrix.setter
    def matrix(self, value):
        chunks, vectorizer, _ = self._state
        self._state = (chunks, vectorizer, value)

    def build(self, documents):
        """Build the index. documents: list of (doc_name, text)."""
        chunks = []
        for doc_name, text in documents:
            chunks.extend(
                chunk_text(text, doc_name, self.chunk_words, self.overlap)
            )
        if not chunks:
            self._state = ([], None, None)
            return
        # max_features keeps the matrix small on bigger doc sets.
        # token_pattern keeps single-character tokens: sklearn's
        # default needs 2+ characters, so "5" and "6" never enter the
        # vocabulary and "section 5" ranks the section 6 doc first
        # strip_accents folds café/résumé to cafe/resume on both sides,
        # so an unaccented query still finds accented documents (and
        # the other way around) instead of scoring zero
        vectorizer = TfidfVectorizer(
            stop_words="english", max_features=20000,
            token_pattern=r"(?u)\b\w+\b", strip_accents="unicode",
        )
        try:
            matrix = vectorizer.fit_transform(c["text"] for c in chunks)
        except ValueError:
            # every chunk is stop words only ("the and of the") - the
            # vectorizer has no vocabulary to build. An empty index
            # instead of a crash: the app still boots and uploads stop
            # 500ing, and the doc simply never matches a query.
            self._state = ([], None, None)
            return
        self._state = (chunks, vectorizer, matrix)

    def retrieve(self, query, k=5):
        """Top-k chunks for query, highest cosine score first.

        Each hit: {doc_name, chunk_id, text, score}. Zero-score hits dropped.
        A non-positive k returns no hits instead of slicing backwards
        (argsort()[::-1][:-1] would silently return almost everything).
        """
        # unpack once: the three locals always belong to the same build,
        # even if another thread swaps in a fresh index mid-retrieve
        chunks, vectorizer, matrix = self._state
        if not chunks or vectorizer is None:
            return []
        if k <= 0:
            return []
        q_vec = vectorizer.transform([query])
        scores = cosine_similarity(q_vec, matrix)[0]
        order = scores.argsort()[::-1][:k]
        hits = []
        for i in order:
            if scores[i] <= 0:
                continue
            c = chunks[int(i)]
            hits.append({
                "doc_name": c["doc_name"],
                "chunk_id": c["chunk_id"],
                "text": c["text"],
                "score": float(scores[i]),
            })
        return hits

    # TODO: embeddings upgrade — replace TfidfVectorizer with sentence-transformers
    # and cosine_similarity with a dot product over normalized vectors. The chunk
    # dicts and retrieve() signature can stay exactly the same.

    def save(self, path):
        """Persist the built index so the web app doesn't rebuild on boot."""
        with open(path, "wb") as f:
            pickle.dump({
                "chunks": self.chunks,
                "vectorizer": self.vectorizer,
                "matrix": self.matrix,
                "chunk_words": self.chunk_words,
                "overlap": self.overlap,
            }, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        idx = cls(data["chunk_words"], data["overlap"])
        idx.chunks = data["chunks"]
        idx.vectorizer = data["vectorizer"]
        idx.matrix = data["matrix"]
        return idx
