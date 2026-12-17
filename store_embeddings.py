
import json
import chromadb
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent
EMBEDDINGS_DIR = BASE_DIR / "04_Embeddings"
DB_DIR = BASE_DIR / "07_Vector_Database"

# Create persistent ChromaDB client
client = chromadb.PersistentClient(path=str(DB_DIR))

# Create or access collection
collection = client.get_or_create_collection(
    name="agrisathi_knowledge",
    metadata={"description": "Agricultural knowledge base for AgriSathi"}
)

# Read and store embedding files
total_stored = 0

for file_path in sorted(EMBEDDINGS_DIR.glob("*_embeddings.jsonl")):
    print(f"\nProcessing: {file_path.name}")

    ids = []
    documents = []
    embeddings = []
    metadatas = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            document_name = str(record["document"])
            chunk_id = str(record["chunk_id"])
            text = record["text"]
            embedding = record["embedding"]

            ids.append(f"{document_name}_{chunk_id}")
            documents.append(text)
            embeddings.append(embedding)

            metadata = {
                "document": document_name,
                "chunk_id": chunk_id,
                "embedding_model": str(record["embedding_model"]),
                "embedding_dimension": int(record["embedding_dimension"])
            }

            if record.get("page") is not None:
                metadata["page"] = int(record["page"])

            metadatas.append(metadata)

    if ids:
        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

    total_stored += len(ids)
    print(f"Stored: {len(ids)} chunks")

print("\nVECTOR DATABASE CREATION COMPLETED!")
print("Total embeddings processed:", total_stored)
print("Total records in ChromaDB:", collection.count())
print("Database location:", DB_DIR)
