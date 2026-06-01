from fastapi import FastAPI
import chromadb
from sentence_transformers import SentenceTransformer
import os

app = FastAPI()

client = chromadb.Client()
model = SentenceTransformer("all-MiniLM-L6-v2")


@app.get("/search")
def search(folder_path: str, query: str):

    collection = client.get_or_create_collection("documents")

    docs = []
    ids = []

    for index, file_name in enumerate(os.listdir(folder_path)):
        if file_name.endswith(".txt"):

            file_path = os.path.join(folder_path, file_name)

            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

                docs.append(content)
                ids.append(str(index))

    collection.delete(where={})  # optional

    embeddings = model.encode(docs)

    collection.add(
        ids=ids,
        documents=docs,
        embeddings=embeddings.tolist()
    )

    query_embedding = model.encode(query)

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=3
    )

    return {
        "query": query,
        "results": results["documents"][0]
    }