
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).parent

INPUT_DIR = (
    BASE_DIR / "03_Data_Preprocessing" / "06_Chunked_Data"
)

OUTPUT_DIR = BASE_DIR / "04_Embeddings"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

print("Loading multilingual embedding model...")
model = SentenceTransformer(MODEL_NAME)

total_embeddings = 0

for input_file in sorted(INPUT_DIR.glob("*.jsonl")):

    print(f"\nProcessing: {input_file.name}")

    records = []

    with input_file.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    texts = [record["text"] for record in records]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    output_file = (
        OUTPUT_DIR / f"{input_file.stem}_embeddings.jsonl"
    )

    with output_file.open("w", encoding="utf-8") as file:

        for record, embedding in zip(records, embeddings):

            output_record = {
                **record,
                "embedding_model": MODEL_NAME,
                "embedding_dimension": len(embedding),
                "embedding": embedding.tolist()
            }

            file.write(
                json.dumps(output_record, ensure_ascii=False) + "\n"
            )

    total_embeddings += len(embeddings)

    print(f"Embeddings generated: {len(embeddings)}")
    print(f"Saved: {output_file.name}")

print("\nEMBEDDING GENERATION COMPLETED!")
print(f"Total embeddings generated: {total_embeddings}")
print(f"Output folder: {OUTPUT_DIR}")
