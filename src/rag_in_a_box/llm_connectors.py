import openai
import ollama
import config  # Import centralized settings

# Use the STRICT System Prompt from config
messages = [
    {"role": "system", "content": config.SYSTEM_PROMPT},
]

def format_chat_history(chat_history):
    """
    Formats the chat history for the LLM.
    Limits history to the last N turns to save tokens/memory.
    """
    formatted_history = []
    
    # SLICE HISTORY: Keep only the last N interactions
    recent_history = chat_history[-config.HISTORY_LIMIT:]
    
    for human, assistant in recent_history:
        formatted_history.append({"role": "user", "content": human})
        formatted_history.append({"role": "assistant", "content": assistant})
    return formatted_history

def get_llm_response_openai(query: str, context: str, model: str, chat_history=None):
    current_messages = messages.copy()
    if chat_history:
        current_messages.extend(format_chat_history(chat_history))

    current_messages.append({"role": "user", "content": f"Context: {context}\n\nQuestion: {query}"})
    
    response = openai.chat.completions.create(
        model=model,
        messages=current_messages,
        stream=True
    )
    return response


def get_llm_response_ollama(query: str, context: str, model: str, chat_history=None):
    current_messages = messages.copy()
    if chat_history:
        current_messages.extend(format_chat_history(chat_history))

    current_messages.append({"role": "user", "content": f"Context: {context}\n\nQuestion: {query}"})
    
    response = ollama.chat(
        model=model,
        messages=current_messages,
        stream=True
    )
    return response