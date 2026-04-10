import os
import json 
import faiss
import numpy as np
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer

def build_vector_index():
    print("---1. Connecting to MongoDB ---")
    client = MongoClient("mongodb://localhost:27017/")
    db = client["market_db"]
    collection = db["news_collection"]

    # Fetch all articles we ingested using Spark
    articles = list(collection.find({} , {"_id" : 0}))
    if not articles:
        print("Error: No articles found in MongDb. Did the spark pipeline run ?")
        return
    
    print(f"Success! Found {len(articles)} articles in the database")
    
    print("---2. Loading Embedding Model ---")
    # We use a lightweight, highly efficient model for semantic search
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    print("---3. Generating Vector Embeddings")
    # We combine the title and content so the AI has maximum context
    texts_to_embeds = [f"{a['title']} - {a['content']}" for a in articles]

    # This step translates the English text into high-dimensional math
    embeddings = model.encode(texts_to_embeds , show_progress_bar=True)

    # FAISS requires the math to be in a specific float32 format
    embeddings = np.array(embeddings).astype('float32')

    print("---4. Building FIASS Vector Index ---")
    # The MiniLM model outputs vectors with 384 dimensions
    dimension = 384
    index = faiss.IndexFlatL2(dimension)

    # Add our article vectors to the search index
    index.add(embeddings)

    print("---5. Saving Index and Metadata ---")
    # Create a directory to store our RAG data
    os.makedirs("rag_storage" , exist_ok=True)

    # Save the math index
    faiss.write_index(index , "rag_storage/market_news.index")

    # Save the actual text so we can retrieve it later
    with open("rag_storage/news_metadata.json" , "w") as f :
        json.dump(articles , f , default=str)
    
    print("Success! Local Vector Database is fully operational.")

if __name__ == '__main__':
    build_vector_index()
