from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()


def main() -> None:
    parser = argparse.ArgumentParser(description="List Qdrant collections and view stored data.")
    parser.add_argument("--collection", default="ai_ml_dl_book", help="Collection to preview.")
    parser.add_argument("-n", "--limit", type=int, default=3, help="Points to show.")
    args = parser.parse_args()

    client = QdrantClient(url=os.environ["QDRANT_URL"], check_compatibility=False)

    print("Collections:")
    for c in client.get_collections().collections:
        print(f"  - {c.name}  ({client.count(c.name).count} points)")

    print(f"\nPreview of '{args.collection}':")
    points, _ = client.scroll(args.collection, limit=args.limit, with_payload=True, with_vectors=True)
    for p in points:
        payload = dict(p.payload)
        text = payload.pop("text", "")
        print(f"\nid: {p.id}")
        print(f"metadata: {payload}")
        print(f"text: {text[:200]}...")
        print(f"vector: {len(p.vector)} dims, first 5 = {[round(x, 4) for x in p.vector[:5]]}")


if __name__ == "__main__":
    main()
