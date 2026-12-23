import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

SOURCE_NAME = "DTCT德塔森特样本册2025.10.pdf"
PDF_PATH = BASE_DIR / "data" / SOURCE_NAME
CHROMA_DIR = str(BASE_DIR / "chroma_db")
DB_PATH = str(BASE_DIR / "qa_history.db")