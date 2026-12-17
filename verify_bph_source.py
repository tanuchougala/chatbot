
import json
from pathlib import Path

DATA_DIR = Path("03_Data_Preprocessing/06_Chunked_Data")

SEARCH_TERMS = [
    "brown planthopper",
    "planthopper",
    "Nilaparvata lugens"
]
print("\nAGRISATHI - BROWN PLANTHOPPER SOURCE VERIFICATION")
print("=" * 60)

found = 0

for file_path in DATA_DIR.rglob("*.jsonl"):
    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                record = json.loads(line)
                text = str(record.get("text", record.get("content", "")))

                matched = [
                    term for term in SEARCH_TERMS
                    if term.lower() in text.lower()
                ]

                if matched:
                    found += 1
                    print(f"\nFile: {file_path.name}")
                    print(f"Line: {line_number}")
                    print(f"Matched terms: {', '.join(matched)}")
                    print("-" * 60)
                    print(text[:1800])
                    print()

            except json.JSONDecodeError:
                continue

print("=" * 60)
print("Total matching chunks:", found)
