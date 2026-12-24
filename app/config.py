import os

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"  # offline dry-run for tests
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.64"))  # calibrated on Sound.pdf (in>=0.654, out<=0.62)
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.69"))  # calibrated via golden set
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
DATA_DIR = os.getenv("DATA_DIR", "data")
USE_OLLAMA = os.getenv("USE_OLLAMA", "0") == "1"
