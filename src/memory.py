"""STEP 1 of the chat flow: conversation history with an incremental summary.

- Short conversations (<= RECENT_MESSAGES messages, none longer than MAX_MESSAGE_TOKENS)
  are used as they are.
- Otherwise the last RECENT_MESSAGES messages are kept (each cut to MAX_MESSAGE_TOKENS)
  and all older messages are folded into a stored summary. The summary remembers the
  last message it covers, so only newly-old messages are added on the next turn.
"""
import logging
import re

import config
from llm_client import chat
from prompt_templates import build_summary_messages
from vector_store import load_chat_messages, load_conversation_summary, save_conversation_summary

log = logging.getLogger("chat_flow")


def count_tokens(text):
    """Estimated token count (no tokenizer in the stack: ~CHARS_PER_TOKEN chars per token)."""
    return -(-len(text) // config.CHARS_PER_TOKEN)  # ceil division


def truncate_to_tokens(text, max_tokens):
    """Cut text to about max_tokens, on a word boundary."""
    max_chars = max_tokens * config.CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    if " " in cut:
        cut = cut[: cut.rindex(" ")]
    return cut.rstrip() + "…"


def clamp_summary(summary):
    """Keep the summary within SUMMARY_MAX_TOKENS, ending on a full sentence when possible."""
    if count_tokens(summary) <= config.SUMMARY_MAX_TOKENS:
        return summary
    cut = summary[: config.SUMMARY_MAX_TOKENS * config.CHARS_PER_TOKEN]
    sentence_ends = [m.end() for m in re.finditer(r"[.!?](\s|$)", cut)]
    if sentence_ends and count_tokens(cut[: sentence_ends[-1]]) >= config.SUMMARY_MIN_TOKENS:
        return cut[: sentence_ends[-1]].strip()
    return truncate_to_tokens(summary, config.SUMMARY_MAX_TOKENS)


def needs_summary(messages):
    """True when the history is too long or contains an over-long message."""
    return (
        len(messages) > config.RECENT_MESSAGES
        or any(count_tokens(m["content"]) > config.MAX_MESSAGE_TOKENS for m in messages)
    )


def shorten_messages(messages):
    """Copy of the messages with each one cut to MAX_MESSAGE_TOKENS."""
    return [{**m, "content": truncate_to_tokens(m["content"], config.MAX_MESSAGE_TOKENS)} for m in messages]


async def summarize(previous_summary, new_messages):
    """Ask the LLM to fold new_messages into previous_summary (100-200 tokens)."""
    messages = build_summary_messages(previous_summary, new_messages)
    summary = await chat(messages, temperature=config.SUMMARY_TEMPERATURE,
                         max_tokens=config.SUMMARY_MAX_TOKENS)
    return clamp_summary(summary.strip())


async def update_summary(user_id, conversation_id, older_messages):
    """Return the summary of older_messages, re-using and extending the stored one."""
    stored = load_conversation_summary(config.CHAT_COLLECTION, user_id, conversation_id)
    previous_summary = stored["summary"] if stored else ""
    covers_until = stored["covers_until"] if stored else float("-inf")

    # Only messages that are not in the stored summary yet.
    new_messages = [m for m in older_messages if m["created_at"] > covers_until]
    if not new_messages:
        return previous_summary

    try:
        summary = await summarize(previous_summary, new_messages)
    except Exception as error:  # LLM down: keep going with what we have
        log.warning("Summary failed, using previous summary: %s", error)
        return previous_summary

    if not summary:
        return previous_summary

    save_conversation_summary(config.CHAT_COLLECTION, user_id, conversation_id,
                              summary, covers_until=new_messages[-1]["created_at"])
    return summary


async def load_history(user_id, conversation_id):
    """STEP 1: return (summary, recent_messages) for this user's conversation."""
    messages = load_chat_messages(config.CHAT_COLLECTION, user_id, conversation_id)

    if not needs_summary(messages):
        return "", messages

    older = messages[: -config.RECENT_MESSAGES]
    recent = shorten_messages(messages[-config.RECENT_MESSAGES :])
    summary = await update_summary(user_id, conversation_id, older) if older else ""
    return summary, recent
