import os
import uuid
from functools import lru_cache

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from qdrant_client.models import Distance, Modifier, PointStruct, SparseVectorParams, VectorParams

load_dotenv()

DEFAULT_COLLECTION = "ai_ml_ali_book"
DENSE = "dense"
SPARSE = "sparse"


@lru_cache(maxsize=1)
def get_client():
    return QdrantClient(url=os.environ["QDRANT_URL"])


def ensure_collection(vector_size, collection=DEFAULT_COLLECTION):
    client = get_client()
    if client.collection_exists(collection):
        sparse = client.get_collection(collection).config.params.sparse_vectors or {}
        if SPARSE in sparse:
            return
        print(f"Recreating collection '{collection}' for hybrid search (old one had no sparse vectors)")
        client.delete_collection(collection)

    client.create_collection(
        collection_name=collection,
        vectors_config={DENSE: VectorParams(size=vector_size, distance=Distance.COSINE)},
        sparse_vectors_config={SPARSE: SparseVectorParams(modifier=Modifier.IDF)},
    )


def make_point(chunk):
    meta = chunk["metadata"]
    chunk_id = chunk.get("id") or meta["chunk_index"]
    point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{meta['source']}#{chunk_id}"))
    return PointStruct(
        id=point_id,
        vector={DENSE: chunk["embedding"], SPARSE: chunk["sparse_embedding"]},
        payload={"text": chunk["text"], **meta},
    )


def upsert_chunks(chunks, collection=DEFAULT_COLLECTION, batch_size=64):
    points = [make_point(chunk) for chunk in chunks]
    get_client().upload_points(collection, points, batch_size=batch_size)
    return len(points)


def search(query_vector, limit=5, collection=DEFAULT_COLLECTION, query_filter=None):
    result = get_client().query_points(
        collection_name=collection,
        query=query_vector,
        using=DENSE,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
    )
    return result.points


def hybrid_search(dense_vector, sparse_vector, limit=20,
                  collection=DEFAULT_COLLECTION, query_filter=None):
    return get_client().query_points(
        collection_name=collection,
        prefetch=[
            models.Prefetch(query=dense_vector, using=DENSE,
                            limit=limit * 2, filter=query_filter),
            models.Prefetch(query=sparse_vector, using=SPARSE,
                            limit=limit * 2, filter=query_filter),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
        with_payload=True,
    ).points


# =============================================================================
# Chat memory (messages, summaries, past-question vectors) for chat_flow.py
#
# Everything lives in one Qdrant collection (config.CHAT_COLLECTION):
#   kind="message"  one point per message. User messages carry the dense vector of the
#                   ORIGINAL question (searched in STEP 2); assistant messages have no
#                   vector and point back to their question via "answer_to".
#   kind="summary"  one point per conversation with the running summary and the
#                   created_at of the last message it covers.
# Every read filters on user_id, so a user never sees another user's data.
# =============================================================================

def _match(key, value):
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def ensure_chat_collection(vector_size, collection):
    """Create the chat collection (and payload indexes for filtering) if it is missing."""
    client = get_client()
    if client.collection_exists(collection):
        return
    client.create_collection(
        collection_name=collection,
        vectors_config={DENSE: VectorParams(size=vector_size, distance=Distance.COSINE)},
    )
    for field in ("user_id", "conversation_id", "kind", "role", "answer_to"):
        client.create_payload_index(collection, field, models.PayloadSchemaType.KEYWORD)


def _scroll_all(collection, query_filter):
    """Read every point matching a filter (payload only)."""
    client = get_client()
    if not client.collection_exists(collection):
        return []
    points, offset = [], None
    while True:
        batch, offset = client.scroll(collection, scroll_filter=query_filter, limit=256,
                                      offset=offset, with_payload=True, with_vectors=False)
        points.extend(batch)
        if offset is None:
            return points


def save_chat_message(collection, user_id, conversation_id, message_id, role, content,
                      created_at, vector=None, answer_to=None, sources=None):
    """Store one message. Pass `vector` for user questions so they can be found later."""
    payload = {
        "kind": "message",
        "user_id": user_id,
        "conversation_id": conversation_id,
        "message_id": message_id,
        "role": role,
        "content": content,
        "created_at": created_at,
        "answer_to": answer_to,
        "sources": sources or [],
    }
    point = PointStruct(id=message_id, vector={DENSE: vector} if vector else {}, payload=payload)
    get_client().upsert(collection, [point])


def load_chat_messages(collection, user_id, conversation_id):
    """All messages of one conversation of one user, oldest first."""
    query_filter = models.Filter(must=[
        _match("kind", "message"), _match("user_id", user_id), _match("conversation_id", conversation_id),
    ])
    points = _scroll_all(collection, query_filter)
    return sorted((p.payload for p in points), key=lambda m: m["created_at"])


def search_user_questions(collection, user_id, vector, limit, min_score):
    """Most similar past questions of this user (dense cosine), above min_score."""
    client = get_client()
    if not client.collection_exists(collection):
        return []
    query_filter = models.Filter(must=[
        _match("kind", "message"), _match("role", "user"), _match("user_id", user_id),
    ])
    return client.query_points(
        collection_name=collection, query=vector, using=DENSE, query_filter=query_filter,
        limit=limit, score_threshold=min_score, with_payload=True,
    ).points


def load_answer_to(collection, user_id, question_message_id):
    """The assistant message that answered a given user message (or None)."""
    query_filter = models.Filter(must=[
        _match("kind", "message"), _match("user_id", user_id), _match("answer_to", question_message_id),
    ])
    points = _scroll_all(collection, query_filter)
    return points[0].payload if points else None


def _summary_point_id(user_id, conversation_id):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"summary#{user_id}#{conversation_id}"))


def load_conversation_summary(collection, user_id, conversation_id):
    """The stored summary payload ({summary, covers_until, ...}) or None."""
    client = get_client()
    if not client.collection_exists(collection):
        return None
    points = client.retrieve(collection, [_summary_point_id(user_id, conversation_id)], with_payload=True)
    # Double-check the owner, even though the id already includes the user_id.
    if points and points[0].payload.get("user_id") == user_id:
        return points[0].payload
    return None


def save_conversation_summary(collection, user_id, conversation_id, summary, covers_until):
    """Store the running summary and the created_at of the last message it covers."""
    payload = {
        "kind": "summary",
        "user_id": user_id,
        "conversation_id": conversation_id,
        "summary": summary,
        "covers_until": covers_until,
    }
    point = PointStruct(id=_summary_point_id(user_id, conversation_id), vector={}, payload=payload)
    get_client().upsert(collection, [point])


def list_user_conversations(collection, user_id):
    """One summary per conversation of a user, newest first.

    Conversations are not stored on their own: they are derived from the user's messages.
    Title = first user message, last_message = latest message, updated_at = its created_at.
    """
    query_filter = models.Filter(must=[_match("kind", "message"), _match("user_id", user_id)])
    by_conversation = {}
    for point in _scroll_all(collection, query_filter):
        by_conversation.setdefault(point.payload["conversation_id"], []).append(point.payload)

    conversations = []
    for conversation_id, messages in by_conversation.items():
        messages.sort(key=lambda m: m["created_at"])
        first_user = next((m for m in messages if m["role"] == "user"), messages[0])
        conversations.append({
            "conversation_id": conversation_id,
            "title": first_user["content"],
            "last_message": messages[-1]["content"],
            "updated_at": messages[-1]["created_at"],
        })
    return sorted(conversations, key=lambda c: c["updated_at"], reverse=True)


def delete_conversation(collection, user_id, conversation_id):
    """Remove every message and the summary of one conversation of one user."""
    client = get_client()
    if client.collection_exists(collection):
        client.delete(collection, models.Filter(must=[
            _match("user_id", user_id), _match("conversation_id", conversation_id),
        ]))


def delete_user_chat_data(collection, user_id):
    """Remove every message and summary of a user (used by the tests to clean up)."""
    client = get_client()
    if client.collection_exists(collection):
        client.delete(collection, models.Filter(must=[_match("user_id", user_id)]))


def dense_scores(dense_vector, point_ids, collection=DEFAULT_COLLECTION):
    """Cosine similarity of the given chunk points to a query vector: {point_id: score}.

    Hybrid search ranks with RRF, whose scores are ranks, not similarities. This gives the
    real similarity so a threshold can be applied.
    """
    if not point_ids:
        return {}
    points = get_client().query_points(
        collection_name=collection, query=dense_vector, using=DENSE,
        query_filter=models.Filter(must=[models.HasIdCondition(has_id=point_ids)]),
        limit=len(point_ids), with_payload=False,
    ).points
    return {p.id: p.score for p in points}
