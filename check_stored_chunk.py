
import chromadb
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent
DB_DIR = BASE_DIR / "07_Vector_Database"

# Connect to ChromaDB
client = chromadb.PersistentClient(path=str(DB_DIR))

collection = client.get_collection(
    name="agrisathi_knowledge"
)

# Retrieve records with chunk ID 34
results = collection.get(
    where={"chunk_id": "34"},
    include=["documents", "metadatas"]
)

print("Matching records:", len(results["ids"]))

# Find Brown Planthopper information
found = False

for i, doc in enumerate(results["documents"]):
    metadata = results["metadatas"][i]

    if "brown planthopper" in doc.lower():
        found = True

        print("\nBROWN PLANTHOPPER FOUND IN CHROMADB!")
        print("Document:", metadata["document"])
        print("Chunk ID:", metadata["chunk_id"])
        print("Page:", metadata.get("page"))

        print("\nStored text:")
        print(doc[:3000])

if not found:
    print("\nBrown Planthopper information was not found in these records.")
