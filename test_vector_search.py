
import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent
DB_DIR = BASE_DIR / "07_Vector_Database"

# Load the same embedding model used earlier
model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# Connect to ChromaDB
client = chromadb.PersistentClient(path=str(DB_DIR))

collection = client.get_collection(
    name="agrisathi_knowledge"
)

# Ask a question
query = input("\nEnter your agriculture question: ")

# Convert question into an embedding
query_embedding = model.encode(
    query,
    normalize_embeddings=True
).tolist()

# Search the database
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)

# Display retrieved information
print("\nRELEVANT AGRICULTURAL INFORMATION")
print("=" * 50)

for i, document in enumerate(results["documents"][0]):
    metadata = results["metadatas"][0][i]
    distance = results["distances"][0][i]

    print(f"\nResult {i + 1}")
    print("Document:", metadata["document"])
    print("Page:", metadata.get("page", "Not available"))
    print("Distance:", round(distance, 4))
    print("Information:")
    print(document[:1000])
    print("-" * 50)
