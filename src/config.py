import os

from dotenv import load_dotenv

load_dotenv()


def env_int(name, default):
    return int(os.getenv(name, default))


def env_float(name, default):
    return float(os.getenv(name, default))

RECENT_MESSAGES = env_int("RECENT_MESSAGES", 10)
MAX_MESSAGE_TOKENS = env_int("MAX_MESSAGE_TOKENS", 200)
SUMMARY_MIN_TOKENS = 100
SUMMARY_MAX_TOKENS = 200
CHARS_PER_TOKEN = 4

SIMILAR_QUESTIONS_LIMIT = env_int("SIMILAR_QUESTIONS_LIMIT", 3)
SIMILAR_QUESTION_MIN_SCORE = env_float("SIMILAR_QUESTION_MIN_SCORE", 0.75)
QUESTIONS_COLLECTION = os.getenv("QUESTIONS_COLLECTION", "past_questions")

RETRIEVAL_CANDIDATES = env_int("RETRIEVAL_CANDIDATES", 20)
CHUNK_LIMIT = env_int("CHUNK_LIMIT", 5)

CHUNK_MIN_SCORE = env_float("CHUNK_MIN_SCORE", 0.5)

SUMMARY_TEMPERATURE = 0
REWRITE_TEMPERATURE = 0
ANSWER_TEMPERATURE = env_float("ANSWER_TEMPERATURE", 0.1)

DEBUG = os.getenv("DEBUG", "false").lower() in ("1", "true", "yes")
