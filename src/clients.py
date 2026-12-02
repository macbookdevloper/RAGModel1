import asyncio
import os
import weakref

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

API_KEY = "EMPTY"

# One client per event loop: an AsyncOpenAI client cannot be reused after its loop is closed
# (each asyncio.run() makes a new loop), so clients are cached per loop, not globally.
_clients_by_loop = weakref.WeakKeyDictionary()
_model_ids = {}


def _get_client(url_env, timeout):
    loop = asyncio.get_running_loop()
    clients = _clients_by_loop.setdefault(loop, {})
    key = (url_env, timeout)
    if key not in clients:
        clients[key] = AsyncOpenAI(base_url=os.environ[url_env], api_key=API_KEY, timeout=timeout)
    return clients[key]


def get_llm_client(timeout=300):
    return _get_client("VLLM_URL", timeout)


def get_embeddings_client(timeout=120):
    return _get_client("VLLM_EMBEDDINGS_URL", timeout)


async def get_model(client):
    url = str(client.base_url)
    if url not in _model_ids:
        models = await client.models.list()
        _model_ids[url] = models.data[0].id
    return _model_ids[url]
