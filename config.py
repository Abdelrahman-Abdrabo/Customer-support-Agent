"""Settings and logging.
Every value comes from the environment, so nothing has to be edited in the code.
The .env file is read first (see .env.example).
"""

import logging
import os

from dotenv import load_dotenv

load_dotenv()

# --- settings ---------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
REQUEST_TIMEOUT = float(os.getenv("LLM_REQUEST_TIMEOUT", "30"))
MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# How many negative messages in a row it takes before a human takes over.
# A neutral or positive message resets the count to zero, so 4 means: four unhappy
# messages in a row, not four unhappy messages spread over the conversation.
NEGATIVE_TURNS_BEFORE_ESCALATION = 4

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "7860"))


def setup_logging() -> None:
    """One readable line per event. The level comes from LOG_LEVEL."""
    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # These libraries log every HTTP request; keep them quiet.
    for name in ("httpx", "httpcore", "urllib3", "groq", "gradio"):
        logging.getLogger(name).setLevel(logging.WARNING)


def check_settings() -> str | None:
    """Return a plain message if something is missing, otherwise None."""
    if not GROQ_API_KEY:
        return (
            "GROQ_API_KEY is not set. Copy .env.example to .env and put your Groq API key "
            "in it. You can create a key at https://console.groq.com/keys."
        )
    return None
