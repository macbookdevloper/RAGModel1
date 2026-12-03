import os
import uuid
from functools import lru_cache

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from qdrant_client.models import (
    Distance,
    HnswConfigDiff,
    Modifier,
    MultiVectorComparator,
    MultiVectorConfig,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)

load_dotenv()

DEFAULT_COLLECTION = "ai_ml_ali_book"
DENSE = "dense"
SPARSE = "sparse"
COLBERT = "colbert"
COLBERT_DISTANCE = Distance.DOT

@lru_cache(maxsize=1)
def get_client():
    return QdrantClient(url=os.environ["QDRANT_URL"])


def ensure_collection(vector_size, colbert_size, collection=DEFAULT_COLLECTION):
    client = get_client()
    if client.collection_exists(collection):
        params = client.get_collection(collection).config.params
        vectors = params.vectors if isinstance(params.vectors, dict) else {}
        if (
            SPARSE in (params.sparse_vectors or {})
            and DENSE in vectors and vectors[DENSE].size == vector_size
            and COLBERT in vectors and vectors[COLBERT].size == colbert_size
            and vectors[COLBERT].distance == COLBERT_DISTANCE
        ):
            return
        print(f"Recreating collection '{collection}' (vector types, sizes or distance changed)")
        client.delete_collection(collection)

    client.create_collection(
        collection_name=collection,
        vectors_config={
            DENSE: VectorParams(size=vector_size, distance=COLBERT_DISTANCE),
            COLBERT: VectorParams(
                size=colbert_size,
                distance=COLBERT_DISTANCE,
                multivector_config=MultiVectorConfig(comparator=MultiVectorComparator.MAX_SIM),
                hnsw_config=HnswConfigDiff(m=16,ef_construct=200,full_scan_threshold=1000),
            ),
        },
        sparse_vectors_config={SPARSE: SparseVectorParams(modifier=Modifier.IDF)},
    )


def make_point(chunk):
    meta = chunk["metadata"]
    chunk_id = chunk.get("id") or meta["chunk_index"]
    point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{meta['source']}#{chunk_id}"))
    return PointStruct(
        id=point_id,
        vector={
            DENSE: chunk["embedding"],
            SPARSE: chunk["sparse_embedding"],
            COLBERT: chunk["colbert_embedding"],
        },
        payload={"text": chunk["text"], **meta},
    )


def upsert_chunks(chunks, collection=DEFAULT_COLLECTION, batch_size=16):
    points = [make_point(chunk) for chunk in chunks]
    get_client().upload_points(collection, points, batch_size=batch_size)
    return len(points)


def delete_source(source, collection=DEFAULT_COLLECTION):
    get_client().delete(
        collection,
        points_selector=models.FilterSelector(filter=models.Filter(
            must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
        )),
    )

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


def hybrid_search(dense_vector, sparse_vector, colbert_vector, limit=20,
                  collection=DEFAULT_COLLECTION, query_filter=None):
    return get_client().query_points(
        collection_name=collection,
        prefetch=[
            models.Prefetch(query=dense_vector, using=DENSE,
                            limit=limit * 2, filter=query_filter),
            models.Prefetch(query=sparse_vector, using=SPARSE,
                            limit=limit * 2, filter=query_filter),
        ],
        query=colbert_vector,
        using=COLBERT,
        limit=limit,
        with_payload=True,
    ).points


def _match(key, value):
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def ensure_questions_collection(vector_size, collection):
    client = get_client()
    if client.collection_exists(collection):
        return
    client.create_collection(
        collection_name=collection,
        vectors_config={DENSE: VectorParams(size=vector_size, distance=Distance.COSINE)},
    )
    for field in ("user_id", "conversation_id"):
        client.create_payload_index(collection, field, models.PayloadSchemaType.KEYWORD)


def save_question(collection, vector, question, user_id, conversation_id, message_id):
    ensure_questions_collection(len(vector), collection)
    point = PointStruct(
        id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"question#{message_id}")),
        vector={DENSE: vector},
        payload={"question": question, "user_id": user_id,
                 "conversation_id": conversation_id, "message_id": message_id},
    )
    get_client().upsert(collection, [point])


def search_questions(collection, vector, user_id, limit, min_score):
    client = get_client()
    if not client.collection_exists(collection):
        return []
    return client.query_points(
        collection_name=collection, query=vector, using=DENSE,
        query_filter=models.Filter(must=[_match("user_id", user_id)]),
        limit=limit, score_threshold=min_score, with_payload=True,
    ).points


def delete_conversation_questions(collection, user_id, conversation_id):
    client = get_client()
    if client.collection_exists(collection):
        client.delete(collection, points_selector=models.FilterSelector(filter=models.Filter(
            must=[_match("user_id", user_id), _match("conversation_id", conversation_id)]
        )))
