import os
import json
import time
from typing import List, Dict
from db_connectors.chroma_connector import ChromaConnector
from loaders.markdown_loader import MarkdownLoader
from loaders.pdf_loader import PdfLoader
import config  # Import your new centralized settings

# Name of the ledger file to track updates
REGISTRY_FILE = config.REGISTRY_FILE

# =============================================================================
#  HELPER FUNCTIONS (Text Processing & Registry)
# =============================================================================

def chunk_text(text: str, chunk_size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> List[str]:
    """
    Splits text into chunks of size `chunk_size` with `overlap`.
    """
    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        
        # Try to find a space to break cleanly so we don't cut words
        if end < text_length:
            last_space = text.rfind(' ', start, end)
            if last_space != -1 and last_space > start:
                end = last_space

        chunk = text[start:end]
        chunks.append(chunk)

        start = end - overlap
        
        # Safety checks to prevent infinite loops
        if start < 0: start = 0
        if start >= end: start = end 

    return chunks

def load_registry(persist_path: str) -> Dict[str, float]:
    """Loads the file registry (ledger) from disk."""
    registry_path = os.path.join(persist_path, REGISTRY_FILE)
    if os.path.exists(registry_path):
        with open(registry_path, 'r') as f:
            return json.load(f)
    return {}

def save_registry(persist_path: str, registry: Dict[str, float]):
    """Saves the file registry (ledger) to disk."""
    registry_path = os.path.join(persist_path, REGISTRY_FILE)
    with open(registry_path, 'w') as f:
        json.dump(registry, f, indent=2)

# =============================================================================
#  CORE FUNCTIONS (Storage & Search)
# =============================================================================

def store_documents(documents: List[Dict], persist_path: str = None):
    """
    Smart Sync: Only adds new files or updates changed files.
    """
    if not persist_path:
        persist_path = config.DEFAULT_PERSIST_PATH
        
    connector = ChromaConnector(persist_path)
    # Use get_or_create_collection to safely handle first run
    collection = connector.client.get_or_create_collection(
        name="default_collection",
        embedding_function=connector.embedding_function,
        metadata={"hnsw:space": "cosine"}
    )
    
    # 1. Load the Ledger
    registry = load_registry(persist_path)
    
    docs_to_add = []
    files_updated = 0
    files_skipped = 0
    
    print(f"Checking {len(documents)} files against registry...")

    for doc in documents:
        filename = doc['doc_name']
        
        # Timestamp captured by your new Loaders
        current_mtime = doc.get('mtime', time.time())
        last_mtime = registry.get(filename)

        # CASE 1: SKIP (File is unchanged)
        if last_mtime and current_mtime <= last_mtime:
            files_skipped += 1
            continue

        # CASE 2: UPDATE (File is newer)
        if last_mtime and current_mtime > last_mtime:
            print(f"♻️  Updating changed file: {filename}")
            try:
                # Delete strictly by source filename
                collection.delete(where={"source": filename})
            except Exception as e:
                print(f"Warning: Could not delete old version of {filename}: {e}")
            files_updated += 1
        else:
            print(f"🆕 New file detected: {filename}")

        # PREPARE FOR ADDITION (Chunking)
        chunks = chunk_text(doc['content'])
        
        for i, chunk_content in enumerate(chunks):
            docs_to_add.append({
                "doc_name": filename, # Clean name for deletion logic
                "part_id": i,         # Track part number separately
                "content": chunk_content,
                "mtime": current_mtime
            })
            
        # Update Ledger in memory
        registry[filename] = current_mtime

    # 3. Batch Add
    if docs_to_add:
        print(f"Syncing {len(docs_to_add)} chunks to database...")
        connector.add_documents("default_collection", docs_to_add)
        
        # Save ledger only if successful
        save_registry(persist_path, registry)
        print("✅ Sync complete.")
    else:
        print("✅ No changes detected.")
        
    print(f"Summary: {files_updated} Updated, {files_skipped} Skipped.")
    return connector, len(docs_to_add)

def search_documents(connector, query: str, filter_filename: str = None):
    """
    Searches the vector database. Supports optional filename filtering.
    """
    where_filter = {"source": filter_filename} if filter_filename else None
    
    # Use the connector's search method to ensure correct embeddings are used
    return connector.search(
        collection_name="default_collection",
        query=query,
        n_results=config.N_RESULTS,
        where=where_filter
    )

def get_document_by_filename(connector, filename: str):
    """
    Metadata Lookup: Retrieves content strictly by filename (no AI search).
    """
    try:
        # Safely get collection
        collection = connector.client.get_or_create_collection(
            name="default_collection",
            embedding_function=connector.embedding_function,
            metadata={"hnsw:space": "cosine"}
        )
        results = collection.get(
            where={"source": filename},
            include=["documents"]
        )
        if not results['ids']:
            return f"No documents found with filename: {filename}"
        return "\n\n--- SEGMENT ---\n\n".join(results['documents'])
    except Exception as e:
        return f"Error looking up file: {str(e)}"

def process_search_results(results: dict, threshold: float = config.DISTANCE_THRESHOLD) -> str:
    """
    Formats results into a Context string. 
    Filters out garbage results based on distance threshold.
    """
    valid_content = []
    
    if not results['documents'] or not results['documents'][0]:
         print("[DEBUG] No documents returned from search")
         return "No relevant documents found."

    # Debug: show what distances we're getting
    print(f"[DEBUG] Search returned {len(results['distances'][0])} results with distances: {results['distances'][0]}")
    print(f"[DEBUG] Threshold: {threshold}")

    # Iterate through content, distance, and metadata simultaneously
    for doc, dist, meta in zip(results['documents'][0], results['distances'][0], results['metadatas'][0]):
        if dist < threshold:
            source_file = meta.get('source', 'Unknown Source')
            entry = f"--- Source: {source_file} ---\n{doc}"
            valid_content.append(entry)
            
    if not valid_content:
        return "No relevant documents found in the database."
        
    return "\n\n".join(valid_content)

def load_documents(loader_type: str, directory_path: str) -> List[Dict]:
    if loader_type == 'pdf':
        loader = PdfLoader(directory_path)
    elif loader_type == 'md':
        loader = MarkdownLoader(directory_path)
    else:
        raise ValueError(f"Unsupported loader type: {loader_type}")
    return loader.load()