
import json
import re
import chromadb

from pathlib import Path
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# Project paths
BASE_DIR = Path(__file__).parent
CHUNKS_DIR = BASE_DIR / "03_Data_Preprocessing" / "06_Chunked_Data"
DB_DIR = BASE_DIR / "07_Vector_Database"

# Load the same multilingual embedding model
print("Loading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# Connect to ChromaDB
client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_collection(
    name="agrisathi_knowledge"
)

# Load all agricultural chunks
print("Loading agricultural documents...")

records = []

for file_path in sorted(CHUNKS_DIR.glob("*.jsonl")):
    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            document = str(record["document"])
            chunk_id = str(record["chunk_id"])

            records.append({
                "id": f"{document}_{chunk_id}",
                "document": document,
                "chunk_id": chunk_id,
                "page": record.get("page"),
                "text": record["text"]
            })

# Prepare BM25 keyword search
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

tokenized_corpus = [
    tokenize(record["text"]) for record in records
]

bm25 = BM25Okapi(tokenized_corpus)

# Hybrid search function
def hybrid_search(question, top_k=5):

    print("\nSearching agricultural knowledge base...")

    query_tokens = tokenize(question)

    # BM25 keyword search
    bm25_scores = bm25.get_scores(query_tokens)

    bm25_ranked = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:10]

    # Vector search
    query_embedding = model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    vector_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=10
    )

    # Reciprocal Rank Fusion
    fused_scores = {}

    for rank, index in enumerate(bm25_ranked):
        record_id = records[index]["id"]
        fused_scores[record_id] = fused_scores.get(record_id, 0) + (
            1 / (60 + rank + 1)
        )

    for rank, record_id in enumerate(vector_results["ids"][0]):
        fused_scores[record_id] = fused_scores.get(record_id, 0) + (
            1 / (60 + rank + 1)
        )

    # Rank combined results
    ranked_ids = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )

    records_by_id = {
        record["id"]: record for record in records
    }

    print("\nHYBRID SEARCH RESULTS")
    print("=" * 60)

    for position, record_id in enumerate(ranked_ids[:top_k], 1):
        record = records_by_id[record_id]

        print(f"\nResult {position}")
        print("Document:", record["document"])
        print("Chunk ID:", record["chunk_id"])
        print("Page:", record["page"])
        print("Combined score:", round(fused_scores[record_id], 5))
        print("\nInformation:")
        print(record["text"][:1500])
        print("-" * 60)


# Ask the farmer's question
question = input("\nEnter your agriculture question: ")

hybrid_search(question)
