"""All limits, thresholds and switches for the chat flow (chat_flow.py) in one place."""
import logging
import os

from dotenv import load_dotenv

load_dotenv()

# --- STEP 1: conversation memory -------------------------------------------
RECENT_MESSAGES = 10          # last N messages sent to the LLM as they are
MAX_MESSAGE_TOKENS = 200      # a recent message longer than this is cut to this size
SUMMARY_MIN_TOKENS = 100      # target length of the summary of older messages
SUMMARY_MAX_TOKENS = 200

# No tokenizer is part of the stack, so tokens are estimated from characters
# (~4 characters per token for English text).
CHARS_PER_TOKEN = 4

# --- STEP 2: similar past questions ----------------------------------------
SIMILAR_QUESTIONS_LIMIT = 3
SIMILAR_QUESTION_MIN_SCORE = 0.75   # cosine similarity (dense vectors)

# --- STEP 4: document retrieval ---------------------------------------------
CHUNK_LIMIT = 20
CHUNK_MIN_SCORE = 0.5               # cosine similarity of the chunk to the rewritten question

# --- LLM temperatures --------------------------------------------------------
SUMMARY_TEMPERATURE = 0
REWRITE_TEMPERATURE = 0
ANSWER_TEMPERATURE = 0

CHAT_COLLECTION = os.getenv("CHAT_COLLECTION", "chat_memory")

# --- Debug -----------------------------------------------------------------
DEBUG = os.getenv("RAG_DEBUG", "0").lower() in ("1", "true", "yes")

if DEBUG:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
