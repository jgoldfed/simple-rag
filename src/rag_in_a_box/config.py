import os

# =============================================================================
#  PATH SETTINGS
# =============================================================================
# Automatically find the project root 
# (assumes this file is located in src/rag_in_a_box/)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))

# Default location for the Vector Database (saved in the project root)
DEFAULT_PERSIST_PATH = os.path.join(PROJECT_ROOT, "chroma_db")
REGISTRY_FILE = "file_registry.json"


# =============================================================================
#  EMBEDDING SETTINGS (The "Memory" Engine)
# =============================================================================
# Set to True to use Ollama (Privacy enabled), False for standard MiniLM/MPNet
USE_OLLAMA_EMBEDDINGS = True

# Settings for Ollama (Local & Private)
OLLAMA_EMBED_MODEL = "nomic-embed-text"
OLLAMA_BASE_URL = "http://localhost:11434/api/embeddings"

# Settings for Standard Local (if you switch USE_OLLAMA_EMBEDDINGS to False)
# LOCAL_EMBED_MODEL = "all-MiniLM-L6-v2" 
LOCAL_EMBED_MODEL = "all-mpnet-base-v2" # Uncomment for higher accuracy


# =============================================================================
#  CHUNKING SETTINGS (How to slice the documents)
# =============================================================================
# Size of each text slice in characters (approx 4 chars = 1 token)
# 1000 chars is roughly 250 words, a good size for Nomic/MiniLM.
CHUNK_SIZE = 1000 

# How much the next slice overlaps with the previous one.
# This ensures sentences aren't cut in half at the boundaries.
CHUNK_OVERLAP = 200


# =============================================================================
#  SEARCH SETTINGS (The "Retrieval" Engine)
# =============================================================================
# How many chunks to retrieve per query
N_RESULTS = 5

# Maximum "Distance" allowed (using cosine distance: 0 = identical, 2 = opposite).
# Anything higher than this is considered "Garbage" and ignored.
# Recommended: 0.4-0.6 for strict, 0.6-0.8 for balanced, 0.8-1.0 for loose
DISTANCE_THRESHOLD = 0.5


# =============================================================================
#  LLM SETTINGS (The "Chat" Engine)
# =============================================================================
DEFAULT_LLM_MODEL = "deepseek-v3.1:671b-cloud"

# How many back-and-forth turns to keep in memory.
# Prevents the "Context Window Exceeded" crash by forgetting old questions.
HISTORY_LIMIT = 5 


# =============================================================================
#  SYSTEM PROMPTS
# =============================================================================
SYSTEM_PROMPT = """You are a strict, factual assistant designed to answer questions based ONLY on the provided context.
Here are your rules:
1. You must answer the user's question using only the information in the 'Context' section below.
2. If the 'Context' is empty or does not contain the answer, you must say: 'I'm sorry, but I don't see that information in your current documents.'
3. Do not use outside knowledge. If the document says the sky is green, you state the sky is green.
4. Do not hallucinate or make up facts to fill gaps.
5. Be as detailed as possible in your answers."""