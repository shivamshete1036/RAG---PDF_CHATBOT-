from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
Python is a programming language.
It supports OOP.
Inheritance is an important concept.
""" * 100

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_text(text)

print("Number of chunks:", len(chunks))

print("\nFirst Chunk:\n")
print(chunks[0])