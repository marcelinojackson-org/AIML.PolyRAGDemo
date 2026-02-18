from ollama import Client

def generate_answer(client, model, query, context_items, config):
    # Format the background information
    # If the context is from the graph, it's a list of factual strings.
    # If it's from fallback, it's a list of text chunks.
    context_str = "\n".join([f"- {item}" for item in context_items])
    
    prompt = f"""
    You are a helpful AI assistant. 
    Use the provided information to answer the question. 
    Stay grounded ONLY in the provided facts.
    If the information is missing or the answer is not in the text, say "I don't know."
    
    INFORMATION:
    {context_str}
    
    QUESTION:
    {query}
    
    ANSWER:
    """
    
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": config['ollama']['temperature'],
            "num_predict": config['ollama']['max_tokens']
        }
    )
    
    return response['message']['content']