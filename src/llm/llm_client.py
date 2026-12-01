import os

import httpx
from dotenv import load_dotenv

load_dotenv()


class LLMClient:
    def __init__(self, timeout=300):
        self.base_url = os.environ["VLLM_URL"].rstrip("/")
        self.timeout = timeout

    async def get_model(self, client):
        response = await client.get(f"{self.base_url}/models")
        response.raise_for_status()
        return response.json()["data"][0]["id"]

    async def chat(self, messages):
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            model = await self.get_model(client)

            response = await client.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": model,
                    "messages": messages,
                    "temperature": 0.2,
                    "max_tokens": 1024,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            response.raise_for_status()

        answer = response.json()["choices"][0]["message"]["content"]
        return answer.strip()
