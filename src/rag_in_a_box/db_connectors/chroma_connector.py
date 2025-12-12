import chromadb
from chromadb.utils import embedding_functions
import httpx
import uuid
from typing import List, Dict

# IMPORT CONFIG
import config

class OllamaEmbeddingFunctionWithTimeout:
    """Custom Ollama embedding function with configurable timeout."""
    
    def __init__(self, url: str, model_name: str, timeout: float = 120.0):
        self._url = url
        self._model_name = model_name
        self._session = httpx.Client(timeout=httpx.Timeout(timeout))
    
    def __call__(self, input: List[str]) -> List[List[float]]:
        embeddings = []
        for text in input:
            response = self._session.post(
                self._url,
                json={"model": self._model_name, "prompt": text}
            )
            response.raise_for_status()
            embeddings.append(response.json()["embedding"])
        return embeddings

class ChromaConnector:
    def __init__(self, persist_path: str = config.DEFAULT_PERSIST_PATH):
        self.client = chromadb.PersistentClient(path=persist_path)
        
        # LOGIC TO SWITCH MODELS BASED ON CONFIG
        if config.USE_OLLAMA_EMBEDDINGS:
            print(f"Initializing Ollama Embeddings: {config.OLLAMA_EMBED_MODEL}")
            self.embedding_function = OllamaEmbeddingFunctionWithTimeout(
                url=config.OLLAMA_BASE_URL,
                model_name=config.OLLAMA_EMBED_MODEL,
                timeout=120.0  # 2 minute timeout per embedding request
            )
        else:
            print(f"Initializing Local Embeddings: {config.LOCAL_EMBED_MODEL}")
            self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=config.LOCAL_EMBED_MODEL
            )

    def add_documents(self, collection_name: str, documents: List[Dict], batch_size: int = 50) -> None:
        """
        Adds chunked documents to Chroma in batches to avoid timeout.
        Expects 'documents' to contain: doc_name, part_id, content, mtime
        """
        try:
            collection = self.client.get_or_create_collection(
                name=collection_name,
                embedding_function=self.embedding_function,
                metadata={"hnsw:space": "cosine"}  # Use cosine distance for Nomic embeddings
            )

            ids = []
            contents = []
            metadatas = []

            for doc in documents:
                ids.append(str(uuid.uuid4()))
                contents.append(doc['content'])
                
                # STORE CLEAN METADATA
                # This allows us to delete by "source" later without worrying about part numbers
                metadatas.append({
                    "source": str(doc['doc_name']),   # Clean filename (e.g. "manual.pdf")
                    "part": doc.get('part_id', 0),    # Part number
                    "last_modified": doc.get('mtime', 0) # Timestamp for versioning
                })

            # Process in batches to avoid timeout with large document sets
            total_batches = (len(ids) + batch_size - 1) // batch_size
            for i in range(0, len(ids), batch_size):
                batch_num = (i // batch_size) + 1
                end_idx = min(i + batch_size, len(ids))
                print(f"Processing batch {batch_num}/{total_batches} ({end_idx}/{len(ids)} chunks)...")
                
                collection.add(
                    ids=ids[i:end_idx],
                    documents=contents[i:end_idx],
                    metadatas=metadatas[i:end_idx]
                )
        except Exception as e:
            raise RuntimeError(f"Failed to load documents: {str(e)}")

    def search(self, collection_name: str, query: str, n_results: int = config.N_RESULTS, where: Dict = None) -> List[Dict]:
        """
        Searches the collection. Supports optional 'where' filtering for metadata.
        """
        try:
            collection = self.client.get_or_create_collection(
                name=collection_name, 
                embedding_function=self.embedding_function,
                metadata={"hnsw:space": "cosine"}  # Use cosine distance for Nomic embeddings
            )
            results = collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where # Pass the metadata filter (if any)
            )
            return results
        except Exception as e:
            raise RuntimeError(f"Failed to search documents: {str(e)}")

    def delete_collection(self, collection_name: str) -> None:
        try:
            self.client.delete_collection(name=collection_name)
            print(f"Collection '{collection_name}' has been deleted successfully.")
        except Exception as e:
            raise RuntimeError(f"Failed to delete collection '{collection_name}': {str(e)}")