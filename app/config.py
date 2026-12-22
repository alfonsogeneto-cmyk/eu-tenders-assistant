import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from groq import Groq

project_folder = Path(__file__).resolve().parents[1]
load_dotenv(project_folder / ".env", override=True)

DATABASE_URL = os.getenv("DATABASE_URL")

gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIMENSIONS = 768
LLM_MODEL = "openai/gpt-oss-120b"