from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_CHUNKS_PATH = (
    "data/chunks/Artificial Intelligence, Machine Learning, and Deep Learning.chunks.json"
)


class Embedder:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        batch_size: int = 16,
        timeout: int = 120,
    ) -> None:
        self.base_url = (base_url or os.environ["VLLM_EMBEDDINGS_URL"]).rstrip("/")
        self.batch_size = batch_size
        self.timeout = timeout
        self.model = model or self._default_model()

    def _default_model(self) -> str:
        resp = requests.get(f"{self.base_url}/models", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["data"][0]["id"]

    def _post_with_retry(self, batch: list[str], retries: int = 5) -> requests.Response:
        for attempt in range(1, retries + 1):
            try:
                resp = requests.post(
                    f"{self.base_url}/embeddings",
                    json={"model": self.model, "input": batch},
                    timeout=self.timeout,
                )
                if resp.status_code < 500:
                    resp.raise_for_status()
                    return resp
                error: Exception = requests.HTTPError(f"{resp.status_code} from server")
            except (requests.ConnectionError, requests.Timeout) as exc:
                error = exc
            if attempt == retries:
                raise error
            wait = 2**attempt
            print(f"  server error ({error}); retry {attempt}/{retries - 1} in {wait}s", flush=True)
            time.sleep(wait)
        raise RuntimeError("unreachable")

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = self._post_with_retry(batch)
            data = sorted(resp.json()["data"], key=lambda d: d["index"])
            vectors.extend(d["embedding"] for d in data)
            print(f"  embedded {min(i + self.batch_size, len(texts))}/{len(texts)}", flush=True)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed chunks via vLLM /v1/embeddings.")
    parser.add_argument("chunks_path", nargs="?", default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("-o", "--output-dir", default="data/embeddings")
    args = parser.parse_args()

    src = Path(args.chunks_path).expanduser().resolve()
    chunks = json.loads(src.read_text(encoding="utf-8"))

    embedder = Embedder(batch_size=args.batch_size)
    print(f"Embedding {len(chunks)} chunks with {embedder.model} ...", flush=True)
    start = time.time()
    vectors = embedder.embed([c["text"] for c in chunks])
    for chunk, vec in zip(chunks, vectors):
        chunk["embedding"] = vec

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / src.name.replace(".chunks.json", ".embeddings.json")
    out_file.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    print(f"Done in {time.time() - start:.0f}s, dim={len(vectors[0])}")
    print(f"  saved: {out_file}")


if __name__ == "__main__":
    main()
