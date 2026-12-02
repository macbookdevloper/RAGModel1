"""
Retriever for mdcg_2021-24.pdf  (parent-child + hybrid search).

How it works, step by step:
  1. Search with TWO methods: vector search (meaning) and BM25 (exact words).
  2. Merge the two result lists with Reciprocal Rank Fusion (RRF).
  3. Shortcuts: "Rule 11" in the question -> put Rule 11 first; "list all rules" -> put the index first.
  4. Expand: a small "rule_class" hit is replaced by its big parent "rule" chunk (full context).
  5. Keep only a few documents so the prompt does not get too long.

Parent-child idea: small chunks are easy to FIND, big chunks are better to ANSWER with.
Only stdlib is used here. Run this file for a self-test (BM25 only, no vector DB needed):
    python src/mdcg_retriever.py
"""
import asyncio
import json
import math
import re
from pathlib import Path

# ---------------------------------------------------------------- constants (all magic numbers)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MDCG_CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks" / "mdcg_chunks.json"  # all chunks incl. rule parents

VECTOR_K = 10  # how many results we take from the vector search
BM25_K = 10  # how many results we take from BM25
RRF_K = 60  # standard RRF constant: bigger = ranks matter less
BM25_K1 = 1.5  # BM25: how fast repeated words stop adding score
BM25_B = 0.75  # BM25: how strongly long documents are punished
MAX_DOCS = 4  # max documents we give to the LLM
MAX_CHARS = 16000  # max total characters we give to the LLM

SEARCHABLE_TYPES = ["section", "rule_class", "index"]  # chunk types that are searched
INDEX_ID = "mdcg-index"
RULE_ID_FORMAT = "mdcg-rule-{:02d}"

# Words that carry no meaning for search (English + a few Hinglish words).
STOPWORDS = [
    "a", "an", "the", "is", "are", "was", "were", "be", "of", "to", "in", "on", "for", "and", "or",
    "what", "which", "how", "do", "does", "this", "that", "it", "as", "by", "with", "me", "my",
    "kya", "hai", "hain", "ka", "ki", "ke", "ko", "se", "mein", "me", "aur", "ya", "yeh", "ye",
    "tha", "thi", "kaun", "kaise", "batao", "bataiye", "karo", "kar", "hota", "hoti",
]
# Words that mean "give me the whole list" (English + Hinglish).
LIST_WORDS = ["list", "all", "overview", "every", "sab", "saare", "sare", "kitne"]


# ---------------------------------------------------------------- loading the data
def load_chunks(path):
    # Reads the json file made by mdcg_chunker.py.
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_chunks(chunks):
    # Parents (type "rule") go to a simple dict "docstore"; everything else is searchable.
    docstore = {}
    searchable = []
    for chunk in chunks:
        chunk_type = chunk["metadata"]["chunk_type"]
        if chunk_type == "rule":
            docstore[chunk["id"]] = chunk
        if chunk_type in SEARCHABLE_TYPES:
            searchable.append(chunk)
    return docstore, searchable


# ---------------------------------------------------------------- BM25 (written from scratch)
def tokenize(text):
    # lowercase -> keep only letters/digits -> remove stopwords.
    words = re.findall(r"[a-z0-9]+", text.lower())
    tokens = []
    for word in words:
        if word not in STOPWORDS:
            tokens.append(word)
    return tokens


def build_bm25_index(chunks):
    # Pre-computes what BM25 needs: word counts per chunk, chunk lengths, and
    # in how many chunks each word appears (document frequency).
    doc_counts = []
    doc_lengths = []
    doc_freq = {}
    for chunk in chunks:
        tokens = tokenize(chunk["text"])
        counts = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        for token in counts:
            doc_freq[token] = doc_freq.get(token, 0) + 1
        doc_counts.append(counts)
        doc_lengths.append(len(tokens))
    average_length = sum(doc_lengths) / max(len(doc_lengths), 1)
    return {"chunks": chunks, "counts": doc_counts, "lengths": doc_lengths,
            "freq": doc_freq, "avg_length": average_length}


def bm25_score_one(query_tokens, counts, length, index):
    # BM25 score of ONE chunk: sum over query words of  idf * (tf * (k1+1)) / (tf + k1 * length_factor)
    total_docs = len(index["chunks"])
    score = 0.0
    for token in query_tokens:
        tf = counts.get(token, 0)
        if tf == 0:
            continue
        df = index["freq"][token]
        idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))  # rare words are worth more
        length_factor = 1 - BM25_B + BM25_B * length / index["avg_length"]
        score += idf * (tf * (BM25_K1 + 1)) / (tf + BM25_K1 * length_factor)
    return score


def bm25_search(query, index, k=BM25_K):
    # Returns the k best chunks for the query (best first). Chunks with score 0 are dropped.
    query_tokens = list(set(tokenize(query)))  # each query word counts once
    scored = []
    for position, chunk in enumerate(index["chunks"]):
        score = bm25_score_one(query_tokens, index["counts"][position], index["lengths"][position], index)
        if score > 0:
            scored.append((score, position))
    scored.sort(reverse=True)
    results = []
    for score, position in scored[:k]:
        results.append(index["chunks"][position])
    return results


# ---------------------------------------------------------------- vector search adapters
def make_langchain_vector_search(vectorstore):
    # Adapter: wraps a LangChain vectorstore into our simple function  vector_search(query, k).
    # The chunk id must be stored in metadata["chunk_id"] (the chunker does this).
    def vector_search(query, k):
        results = vectorstore.similarity_search(query, k=k)
        docs = []
        for result in results:
            docs.append({"id": result.metadata["chunk_id"], "text": result.page_content,
                         "metadata": dict(result.metadata)})
        return docs
    return vector_search


def make_qdrant_vector_search(collection=None):
    # Adapter for THIS project's Qdrant helpers (embed the question, then search Qdrant).
    from embedder import embed_query
    from vector_store import DEFAULT_COLLECTION, search

    def vector_search(query, k):
        query_vector = asyncio.run(embed_query(query))
        hits = search(query_vector, k, collection or DEFAULT_COLLECTION)
        docs = []
        for hit in hits:
            metadata = dict(hit.payload)
            text = metadata.pop("text", "")
            # The other pdf has no chunk_id, so we build an id from source + chunk number.
            doc_id = metadata.get("chunk_id") or f"{metadata.get('source')}#{metadata.get('chunk_index')}"
            docs.append({"id": doc_id, "text": text, "metadata": metadata})
        return docs
    return vector_search


# ---------------------------------------------------------------- the retrieve() steps
def rrf_merge(rankings):
    # Reciprocal Rank Fusion: a doc gets 1/(RRF_K + rank) from every list it appears in.
    # Docs found by BOTH searches therefore rise to the top. Works with lists of any length.
    scores = {}
    docs_by_id = {}
    for ranking in rankings:
        for position, doc in enumerate(ranking):
            rank = position + 1
            scores[doc["id"]] = scores.get(doc["id"], 0.0) + 1.0 / (RRF_K + rank)
            docs_by_id[doc["id"]] = doc
    ordered_ids = sorted(scores, key=scores.get, reverse=True)
    merged = []
    for doc_id in ordered_ids:
        merged.append(docs_by_id[doc_id])
    return merged


def find_rule_numbers(question):
    # "Rule 11 software" -> [11]. Keeps the order in which the numbers were mentioned.
    numbers = []
    for match in re.finditer(r"\brule\s*(\d+)\b", question.lower()):
        number = int(match.group(1))
        if number not in numbers:
            numbers.append(number)
    return numbers


def asks_for_rule_list(question):
    # True for questions like "list all rules", "rules ka overview", "kitne rules hain".
    words = re.findall(r"[a-z0-9]+", question.lower())
    mentions_rules = "rule" in words or "rules" in words
    has_list_word = False
    for word in words:
        if word in LIST_WORDS:
            has_list_word = True
    return mentions_rules and has_list_word


def apply_shortcuts(docs, question, data):
    # Puts the obviously-wanted documents at the very front.
    front = []
    for number in find_rule_numbers(question):
        parent = data["docstore"].get(RULE_ID_FORMAT.format(number))
        if parent is not None:
            front.append(parent)
    if asks_for_rule_list(question):
        index_chunk = data["by_id"].get(INDEX_ID)
        if index_chunk is not None:
            front.insert(0, index_chunk)
    return front + docs


def expand_to_parents(docs, docstore):
    # Replace every small rule_class chunk by its big parent rule, then remove duplicates.
    result = []
    seen_ids = []
    for doc in docs:
        if doc["metadata"].get("chunk_type") == "rule_class":
            parent = docstore.get(doc["metadata"].get("parent_id"))
            if parent is not None:
                doc = parent
        if doc["id"] not in seen_ids:
            seen_ids.append(doc["id"])
            result.append(doc)
    return result


def limit_docs(docs):
    # Keep at most MAX_DOCS documents and about MAX_CHARS characters (best documents first).
    kept = []
    total_chars = 0
    for doc in docs:
        if len(kept) >= MAX_DOCS:
            break
        if kept and total_chars + len(doc["text"]) > MAX_CHARS:
            break
        kept.append(doc)
        total_chars += len(doc["text"])
    return kept


def format_pages(metadata):
    # "33–35" for a page range, "33" for one page. The other pdf only has "page_number".
    start = metadata.get("page_start") or metadata.get("page_number")
    end = metadata.get("page_end") or start
    if start is None:
        return "N/A"
    if start == end:
        return str(start)
    return f"{start}–{end}"  # en dash, as your frontend expects


def make_citation(doc):
    # Exact format your frontend parses:  [mdcg_2021-24.pdf | 33–35 - Heading: Rule 6: <title>]
    metadata = doc["metadata"]
    source = metadata.get("source", "unknown")
    heading = metadata.get("heading") or metadata.get("section") or "N/A"
    return f"[{source} | {format_pages(metadata)} - Heading: {heading}]"


# ---------------------------------------------------------------- main entry point
_data_cache = {}  # loads the json only once


def load_data(path=MDCG_CHUNKS_PATH):
    # Loads chunks and builds everything the retriever needs (docstore + BM25 index).
    chunks = load_chunks(path)
    docstore, searchable = split_chunks(chunks)
    by_id = {}
    for chunk in chunks:
        by_id[chunk["id"]] = chunk
    return {"docstore": docstore, "by_id": by_id, "bm25": build_bm25_index(searchable)}


def get_data():
    # Cached version of load_data().
    if "data" not in _data_cache:
        _data_cache["data"] = load_data()
    return _data_cache["data"]


def retrieve(question, vector_search=None, data=None):
    # Question -> list of docs (each doc = {"id", "text", "metadata", "citation"}), best first.
    data = data or get_data()

    rankings = [bm25_search(question, data["bm25"], BM25_K)]
    if vector_search is not None:  # without it we run BM25 only (used by the self-test)
        rankings.append(vector_search(question, VECTOR_K))

    docs = rrf_merge(rankings)
    docs = apply_shortcuts(docs, question, data)
    docs = expand_to_parents(docs, data["docstore"])
    docs = limit_docs(docs)

    final_docs = []
    for doc in docs:
        final_docs.append({**doc, "citation": make_citation(doc)})  # copy, so the stored chunk stays untouched
    return final_docs


# ---------------------------------------------------------------- self-test
SELF_TEST_CASES = [
    ("list down medical device rule", "mdcg-index"),
    ("Rule 11 software classification", "mdcg-rule-11"),
    ("what is the class of surgical gloves", "mdcg-rule-06"),
    ("class of breast implants", "mdcg-rule-08"),
    ("contact lens cleaning solution class", "mdcg-rule-16"),
]


def self_test():
    # Runs the example questions with BM25 only and checks that the expected doc comes first.
    data = load_data()
    print(f"Loaded {len(data['by_id'])} chunks, {len(data['docstore'])} rule parents\n")
    passed = 0
    for question, expected_id in SELF_TEST_CASES:
        docs = retrieve(question, vector_search=None, data=data)
        first_id = docs[0]["id"] if docs else None
        status = "OK  " if first_id == expected_id else "FAIL"
        if first_id == expected_id:
            passed += 1
        print(f"[{status}] {question!r}  (expected {expected_id})")
        for doc in docs:
            print("        ", doc["citation"])
    print(f"\n{passed}/{len(SELF_TEST_CASES)} passed")


if __name__ == "__main__":
    self_test()
