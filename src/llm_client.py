from clients import get_llm_client, get_model


async def chat(messages, temperature=0, max_tokens=None):
    client = get_llm_client()
    model = await get_model(client)

    response = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return response.choices[0].message.content.strip()

async def chat_with_tools(messages, tools, temperature=0):
    client = get_llm_client()
    model = await get_model(client)

    response = await client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,
        tool_choice="auto",
        temperature=temperature,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return response.choices[0].message

async def chat_stream(messages, temperature=0):
    client = get_llm_client()
    model = await get_model(client)

    stream = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        stream=True,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )

    try:
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    finally:
        await stream.close()
