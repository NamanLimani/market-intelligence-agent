import json
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM , AutoTokenizer
from peft import PeftModel

def load_rag_system():
    print("---1. Waking up Vector Memory. ---")
    # Load the FAISS math index
    index = faiss.read_index("rag_storage/market_news.index")

    # Load the English text backup
    with open("rag_storage/news_metadata.json", "r") as f :
        articles = json.load(f)
    
    # Load the embedding model (to translate the user's question)
    embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

    print("---2. Waking up the Fine-Tuned AI ---")
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(model_id , device_map = device)

    # Snap on your custom LoRA adapters
    model = PeftModel.from_pretrained(base_model , "./financial_agent_model/final_adapters")

    return index , articles , embedder , model , tokenizer , device

def chat():
    index , articles , embedder , model , tokenizer , device = load_rag_system()

    print("\n=========================================================")
    print(" AUTONOMOUS MARKET INTELLIGENCE AGENT ONLINE")
    print("=========================================================\n")

    while True :
        user_input = input("You: ")
        if user_input.lower() == 'exit':
            print("Shutting down ...")
            break

        print("\n Agent: Searching databases ...")

        # 1. Translate the user's question into a vector
        question_vector = embedder.encode([user_input])
        question_vector = np.array(question_vector).astype('float32')

        # 2. Search FAISS for the top 2 most relevant articles
        distances , indices = index.search(question_vector , 2)

        # distances[0][0] targets the distance score of the absolute best match
        if distances[0][0] > 1.5:
            print("\nAgent: I'm sorry, I don't have enough recent market data in my database to confidently answer that.\n")
            continue # This skips the LLM generation and goes back to "You: "

        # 3. Extract the text of those top 2 articles
        retrieved_context = ""

        for i in indices[0]:
            if i != -1: # FAISS returns -1 if it can't find anything
                retrieved_context += f"- {articles[i]['title']} : {articles[i]['content']}\n"
        
        print(f"Agent: Found relevant context! \n {retrieved_context}")
        print("Agent: Synthesizing Answers")

        # 4. Build the "Augmented" Prompt
        # We give the AI the context and explicitly tell it to use it.
        augemented_prompt = f""" context:
        {retrieved_context}
        Based ONLY on the context above , answer the following query.
        User: {user_input}
        Agent:"""

        inputs = tokenizer(augemented_prompt ,return_tensors ="pt").to(device)

        # 5. Generate the final answer
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.3, # Lower temperature makes it more factual and less creative
            do_sample=True,
            pad_token_id = tokenizer.eos_token_id
        )

        response = tokenizer.decode(outputs[0] , skip_special_tokens = True)

        # Clean up the output
        final_answer = response.split("Agent:")[-1].strip()
        print(f"\n>> Final Analysis: \n{final_answer}\n")

if __name__ == '__main__':
    chat()