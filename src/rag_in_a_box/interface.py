import gradio as gr
import os
from typing import List, Dict
import config  # IMPORT CONFIG to get defaults

# Import your existing modules
from main import load_documents
from llm_connectors import get_llm_response_openai, get_llm_response_ollama
from common_utils import store_documents, search_documents, process_search_results
from db_connectors.chroma_connector import ChromaConnector

def load_and_store_documents(loader_type: str, path: str, persist_path: str):
    """
    Loads documents from the specified path and stores them in the vector database.
    """
    # Safety check: ensure path exists
    if not os.path.exists(path):
        return f"Error: The path '{path}' does not exist."
        
    documents = load_documents(loader_type, path)
    if not documents:
        return "No documents found. Check your path and loader type."
        
    connector, chunk_count = store_documents(documents, persist_path)
    return f"Successfully synced {chunk_count} chunks from {len(documents)} files in {path}"

def process_query(query: str, history: List, loader_type: str, path: str, persist_path: str, model: str):
    """
    Handles the chat interaction: Search DB -> Construct Context -> Query LLM
    """
    # Search for relevant documents
    connector = ChromaConnector(persist_path) 
    results = search_documents(connector, query)
    
    # Process results (filtering by threshold is handled inside common_utils now)
    context = process_search_results(results)
    
    # Get response from LLM
    # We check if the model string looks like a GPT model, otherwise default to Ollama
    if model.startswith('gpt'):
        response = get_llm_response_openai(query, context, model, history)
        # Stream OpenAI response
        answer = ""
        for chunk in response:
            if chunk.choices[0].delta.content is not None:
                token = chunk.choices[0].delta.content
                answer += token
                yield answer
    else:
        # Stream Ollama response
        response = get_llm_response_ollama(query, context, model, history)
        answer = ""
        for chunk in response:
            token = chunk['message']['content']
            answer += token
            yield answer

def launch_interface():
    # CALCULATE DEFAULT PATH
    # This dynamically gets C:\Users\YourName\Documents\Obsidian Vault
    default_obsidian_path = os.path.join(os.path.expanduser("~"), "Documents", "Obsidian Vault")
    
    with gr.Blocks(title="RAG in a Box") as demo:
        gr.Markdown("# 📦 RAG in a Box: Obsidian Edition")
        gr.Markdown(f"Current Configured Database: `{config.DEFAULT_PERSIST_PATH}`")
        
        with gr.Row():
            # CHANGED: Default value is now "md" for Obsidian
            loader_type = gr.Radio(
                ["pdf", "md"], 
                label="Loader Type", 
                value="md" 
            )
            
            # CHANGED: Default value uses the dynamic path calculated above
            path = gr.Textbox(
                label="Document Path", 
                value=default_obsidian_path,
                placeholder="C:\\Users\\..."
            )
            
            persist_path = gr.Textbox(
                label="Persist Path (DB)", 
                value=config.DEFAULT_PERSIST_PATH
            )
            
            # CHANGED: Default value pulls from config.py
            # Make sure to update DEFAULT_LLM_MODEL in config.py to "llama3.2" if using local!
            model = gr.Textbox(
                label="Model Name", 
                value=config.DEFAULT_LLM_MODEL
            )
        
        with gr.Row():
            load_btn = gr.Button("🔄 Sync Files to Database", variant="primary")
            load_output = gr.Textbox(label="Sync Status")
        
        # Action for the load button
        load_btn.click(
            load_and_store_documents,
            inputs=[loader_type, path, persist_path],
            outputs=load_output
        )
        
        # Chat Interface
        chatbot = gr.ChatInterface(
            process_query,
            additional_inputs=[loader_type, path, persist_path, model],
            description="Chat with your Obsidian Vault",
            cache_examples=False,
        )
    
    demo.launch()

if __name__ == "__main__":
    launch_interface()