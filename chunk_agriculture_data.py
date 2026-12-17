
import re
import json
from pathlib import Path

BASE_DIR = Path(__file__).parent

INPUT_DIR = (
    BASE_DIR / "03_Data_Preprocessing" / "04_Cleaned_Text"
)

OUTPUT_DIR = (
    BASE_DIR / "03_Data_Preprocessing" / "06_Chunked_Data"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

def split_into_paragraphs(text):
    return [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

def create_chunks(text):
    paragraphs = split_into_paragraphs(text)

    chunks = []
    current_words = []
    current_page = None
    chunk_id = 1

    for paragraph in paragraphs:

        page_match = re.match(
            r"---\s*Page\s+(\d+)\s*---",
            paragraph,
            flags=re.IGNORECASE
        )

        if page_match:
            current_page = int(page_match.group(1))
            paragraph = re.sub(
                r"---\s*Page\s+\d+\s*---",
                "",
                paragraph,
                flags=re.IGNORECASE
            ).strip()

        words = paragraph.split()

        if not words:
            continue

        if len(current_words) + len(words) > CHUNK_SIZE:
            if current_words:
                chunks.append({
                    "chunk_id": chunk_id,
                    "page": current_page,
                    "text": " ".join(current_words)
                })
                chunk_id += 1

                current_words = current_words[-CHUNK_OVERLAP:]

        current_words.extend(words)

    if current_words:
        chunks.append({
            "chunk_id": chunk_id,
            "page": current_page,
            "text": " ".join(current_words)
        })

    return chunks


text_files = sorted(INPUT_DIR.glob("*.txt"))

if not text_files:
    print("No cleaned text files found.")

else:
    for file_path in text_files:

        print(f"\nChunking: {file_path.name}")

        text = file_path.read_text(encoding="utf-8")

        chunks = create_chunks(text)

        output_file = (
            OUTPUT_DIR / f"{file_path.stem}.jsonl"
        )

        with output_file.open(
            "w",
            encoding="utf-8"
        ) as output:

            for chunk in chunks:
                record = {
                    "document": file_path.name,
                    **chunk
                }

                output.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

        print(f"Chunks created: {len(chunks)}")
        print(f"Saved: {output_file.name}")

    print("\nChunking completed!")
