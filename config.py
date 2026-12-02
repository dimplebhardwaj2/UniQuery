from os import getenv

DOC_PATH = "input.pdf"

MODEL_NAME = getenv("UNIQUERY_CHAT_MODEL", "qwen2.5:7b")
EMBEDDING_MODEL = getenv("UNIQUERY_EMBEDDING_MODEL", "bge-m3")

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 300

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(levelname)s - %(module)s - %(message)s"
