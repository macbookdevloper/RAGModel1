import os
import uuid

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

load_dotenv()

DEFAULT_COLLECTION = "ai_ml_ali_book"

class VectorStore:

    def __init__(self, collection=DEFAULT_COLLECTION):
        self.client = QdrantClient(url=os.environ["QDRANT_URL"])
        self.collection = collection

    def ensure_collection(self, vector_size):

        if self.client.collection_exists(self.collection):
            return

        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    def make_point(self, chunk):
        meta = chunk["metadata"]
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{meta['source']}#{meta['chunk_index']}"))
        return PointStruct(
            id=point_id,
            vector=chunk["embedding"],
            payload={"text": chunk["text"], **meta},
        )

    def upsert_chunks(self, chunks, batch_size=64):
        points = [self.make_point(chunk) for chunk in chunks]
        self.client.upload_points(self.collection, points, batch_size=batch_size)
        return len(points)

    def search(self, query_vector, limit=5):
        result = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )
        return result.points
