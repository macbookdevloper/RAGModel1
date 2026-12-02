from clients import get_llm_client, get_model


async def chat(messages):
    client = get_llm_client()
    model = await get_model(client)

    response = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return response.choices[0].message.content.strip()


async def chat_stream(messages):
    """Same as chat(), but gives back the answer piece by piece while the LLM is writing it."""
    client = get_llm_client()
    model = await get_model(client)

    # stream=True -> the server sends many small pieces instead of one big answer.
    stream = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        stream=True,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )

    async for piece in stream:
        # Some pieces are empty (e.g. the last one), so only send real text.
        if piece.choices and piece.choices[0].delta.content:
            yield piece.choices[0].delta.content
