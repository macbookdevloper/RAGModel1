import pytest

import config
import mongo_store
from conftest import FAKE_SUMMARY, count_calls, last_call
from generator import ask_async
from memory import count_tokens, load_history
from prompt_templates import NOT_FOUND_MESSAGE


@pytest.mark.asyncio
async def test_follow_up_is_rewritten(llm_calls, services, user_id, conversation_id):
    await ask_async(user_id, conversation_id, "Tell me about the Aurora X200 laptop")

    result = await ask_async(user_id, conversation_id, "what about its price?")

    rewrite_prompt = last_call(llm_calls, "rewrite")[-1]["content"]
    assert "Tell me about the Aurora X200 laptop" in rewrite_prompt
    assert "what about its price?" in rewrite_prompt

    assert "Aurora X200" in result["question"] and "price" in result["question"].lower()
    assert result["you_mean"] == result["question"]
    assert "$1,299" in result["chunks"][0]["text"]

    answer_prompt = last_call(llm_calls, "answer")[-1]["content"]
    assert "User's original message: what about its price?" in answer_prompt
    assert "[S1] Document: aurora.pdf" in answer_prompt

    messages = mongo_store.get_messages(conversation_id, user_id)
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert messages[2]["rewritten_question"] == result["question"]
    assert mongo_store.get_conversation(conversation_id, user_id)["title"] == "Tell me about the Aurora X200 laptop"


@pytest.mark.asyncio
async def test_fifteen_messages_make_a_summary(llm_calls, user_id, conversation_id):
    ids = [
        mongo_store.add_message(conversation_id, user_id, "user" if i % 2 == 0 else "assistant",
                                f"Message {i} about the Lisbon offsite plans.")
        for i in range(15)
    ]

    summary, recent = await load_history(conversation_id, user_id)

    assert config.SUMMARY_MIN_TOKENS <= count_tokens(summary) <= config.SUMMARY_MAX_TOKENS
    assert summary == FAKE_SUMMARY
    assert len(recent) == config.RECENT_MESSAGES
    assert recent[0]["content"] == "Message 5 about the Lisbon offsite plans."
    assert "Message 4 about" in last_call(llm_calls, "summary")[-1]["content"]
    assert "Message 5 about" not in last_call(llm_calls, "summary")[-1]["content"]
    conversation = mongo_store.get_conversation(conversation_id, user_id)
    assert conversation["summary"] == summary
    assert conversation["summarized_upto_message_id"] == ids[4]

    await load_history(conversation_id, user_id)
    assert count_calls(llm_calls, "summary") == 1

    for i in (15, 16):
        mongo_store.add_message(conversation_id, user_id, "user", f"Message {i} about the Lisbon offsite plans.")
    await load_history(conversation_id, user_id)
    second = last_call(llm_calls, "summary")[-1]["content"]
    assert count_calls(llm_calls, "summary") == 2
    assert "Message 5 about" in second and "Message 6 about" in second and "Message 4 about" not in second
    assert FAKE_SUMMARY in second


@pytest.mark.asyncio
async def test_out_of_docs_question(llm_calls, services, user_id, conversation_id):
    result = await ask_async(user_id, conversation_id, "What is the boiling point of mercury?")

    assert result["answer"] == NOT_FOUND_MESSAGE
    assert result["sources"] == []
    assert result["chunks"] == []
    assert count_calls(llm_calls, "answer") == 0
