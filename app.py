from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

gemini_model = genai.GenerativeModel("gemini-2.5-flash")

reader = PdfReader("uploads/sample.pdf")

text = ""

for page in reader.pages:
    extracted_text = page.extract_text()
    if extracted_text:
        text += extracted_text

print("PDF Loaded Successfully")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_text(text)

print("Total Chunks:", len(chunks))

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(name="pdf_chunks")

if collection.count() == 0:
    print("Storing Chunks...")
    for i, chunk in enumerate(chunks):
        embedding = embedding_model.encode(chunk).tolist()
        collection.add(
            ids=[str(i)],
            documents=[chunk],
            embeddings=[embedding]
        )
    print("Chunks Stored Successfully")
else:
    print("Chunks Already Exist")

while True:
    query = input("\nAsk Question (type exit to quit): ")

    if query.lower() == "exit":
        break

    query_embedding = embedding_model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5
    )

    retrieved_chunks = results["documents"][0]

    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
You are a helpful AI assistant.

Answer the user's question completely and clearly using the provided context.

If the answer spans multiple sentences, provide a complete explanation.

If the context does not contain enough information, say:
"I could not find enough information in the document."

Context:
{context}

Question:
{query}

Answer:
"""

    response = gemini_model.generate_content(prompt)

    print("\nAnswer:")
    print(response.text)