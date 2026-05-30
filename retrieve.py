import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="pdf_chunks"
)

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

query = "What is machine learning?"

query_embedding = model.encode(query).tolist() 
#it content the embedding list

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

print(results["documents"][0])