import os

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

API_KEY = "EMPTY"


def get_llm_client(timeout=300):
    return AsyncOpenAI(base_url=os.environ["VLLM_URL"], api_key=API_KEY, timeout=timeout)


def get_embeddings_client(timeout=120):
    return AsyncOpenAI(base_url=os.environ["VLLM_EMBEDDINGS_URL"], api_key=API_KEY, timeout=timeout)


async def get_model(client):
    models = await client.models.list()
    return models.data[0].id
