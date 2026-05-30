from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

text = "Pyhton is a programming language"

embedding = model.encode(text)

print("vector length", len(embedding))

print("\n First 10 Values: ")

print(embedding[:10])