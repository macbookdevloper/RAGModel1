from llm_client import chat
from mongo_store import get_conversation, save_summary

RECENT_MESSAGES = 10

SUMMARY_PROMPT = """You maintain a running summary of a conversation between a user and an assistant
that answers questions from documents. Update the existing summary with the new messages.
Keep the topics, documents, rules, codes and facts that were discussed, and what the user is interested in.
When the assistant gave a list, record exactly which items it covered (e.g. "listed MDR Rules 1-8 only"),
and note any question the assistant could not answer.
Write at most 200 words. Output only the summary."""

REWRITE_PROMPT = """You rewrite a user's follow-up question into ONE standalone question for a document search engine.
The search engine cannot see the conversation, so the rewritten question must make sense on its own.

Steps:
1. Read the conversation summary and recent messages.
2. Find every word in the latest question that depends on the conversation, and replace it with what it refers to:
   - pronouns and pointers: "it", "this", "that", "they", "these", "that rule", "the same", "above"
   - positions: "the first one", "the 2nd", "the last point", "number 3"
   - remainders and comparisons: "missing", "remaining", "the rest", "others", "more", "next", "also", "too"
   - short follow-ups: "why?", "example?", "in detail", "explain more", "and IVDR?", "what about class III?"
3. Add the topic, document, regulation, rule numbers or codes from the conversation that the question is about.
4. For "missing", "remaining", "the rest", "more" or "next" after a list, name what was already covered,
   and ask for the items NOT covered.

Rules:
- Keep the user's language and all exact names, numbers and codes.
- Keep the user's intent (list, explain, compare, define, detail). Do not answer the question.
- Only return the question unchanged if it has a new topic and no word that depends on the conversation.
- Output only the rewritten question: no quotes, no labels, no explanation.

Examples:
Conversation: assistant listed MDR classification Rules 1 to 8.
Question: list all missing MDR rules
Rewritten: List the MDR classification rules other than Rules 1 to 8 (Rule 9 onwards).

Conversation: user asked about Rule 11 for software.
Question: give an example
Rewritten: Give an example of software classified under MDR Rule 11.

Conversation: assistant explained the Turing Test.
Question: who proposed it and why?
Rewritten: Who proposed the Turing Test and why?

Conversation: user asked about MDR classification rules.
Question: what is a Turing test
Rewritten: what is a Turing test"""


def format_messages(messages):
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


async def summarize(old_summary, messages):
    content = f"Existing summary:\n{old_summary or '(empty)'}\n\nNew messages:\n{format_messages(messages)}"
    return await chat([
        {"role": "system", "content": SUMMARY_PROMPT},
        {"role": "user", "content": content},
    ])


async def build_history(conversation_id, messages):
    older, recent = messages[:-RECENT_MESSAGES], messages[-RECENT_MESSAGES:]
    conversation = get_conversation(str(conversation_id)) or {}
    summary = conversation.get("summary", "")
    summarized_count = conversation.get("summarized_count", 0)

    if len(older) > summarized_count:
        summary = await summarize(summary, older[summarized_count:])
        save_summary(conversation_id, summary, len(older))

    return {
        "summary": summary,
        "messages": [{"role": m["role"], "content": m["content"]} for m in recent],
    }


async def rewrite_question(question, history):
    if not history or (not history["summary"] and not history["messages"]):
        return question

    content = (
        f"Conversation summary:\n{history['summary'] or '(none)'}\n\n"
        f"Recent messages:\n{format_messages(history['messages']) or '(none)'}\n\n"
        f"Latest question: {question}"
    )
    rewritten = await chat([
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content": content},
    ])
    rewritten = rewritten.strip().strip('"') or question
    print(f"Rewritten question: {question!r} -> {rewritten!r}", flush=True)
    return rewritten
