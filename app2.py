##first loading the environment variables required

import os
from dotenv import load_dotenv

load_dotenv()

##loading the api keys
groq_api_key = os.getenv("GROQ_API_KEY")
pine_cone_key = os.getenv("PINECONE_API_KEY")

from langchain_community.retrievers import PineconeHybridSearchRetriever
from pinecone import Pinecone, ServerlessSpec

## 
index_name = "hybrid-search-langchain-pinecone"  # Fixed typo

##initializing the pinecone
pc = Pinecone(api_key=pine_cone_key)

##create the index
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud='aws', region='us-east-1'),
    )

index = pc.Index(index_name)

##storing the embeddings
from langchain_community.embeddings import HuggingFaceEmbeddings  # Updated import
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

from pinecone_text.sparse import BM25Encoder
import time

# Try to initialize BM25 encoder with retry logic
max_retries = 3
for attempt in range(max_retries):
    try:
        print(f"Attempting to initialize BM25 encoder (attempt {attempt + 1}/{max_retries})...")
        bm25_encoder = BM25Encoder().default()
        print("BM25 encoder initialized successfully!")
        break
    except Exception as e:
        print(f"Attempt {attempt + 1} failed: {e}")
        if attempt < max_retries - 1:
            print("Waiting 10 seconds before retry...")
            time.sleep(10)
        else:
            print("All attempts failed. Creating encoder without default model...")
            # Fallback: create encoder without default model
            bm25_encoder = BM25Encoder()

sentences = [
    "The capital of France is Paris.",
    "The capital of Germany is Berlin.",
    "The capital of Italy is Rome.",
    "The capital of Spain is Madrid.",
    "The capital of Portugal is Lisbon.",
]

##applying tfidf values on these sentences
bm25_encoder.fit(sentences)

##storing the files to the json format
bm25_encoder.dump("bm25_encoder.json")

##loading the json file
bm25_encoder = BM25Encoder().load("bm25_encoder.json")


