
import re
import csv
import unicodedata
from pathlib import Path

BASE_DIR = Path(__file__).parent

INPUT_DIR = (
    BASE_DIR / "03_Data_Preprocessing" / "04_Cleaned_Text"
)

OUTPUT_DIR = (
    BASE_DIR / "03_Data_Preprocessing" / "05_Quality_Report"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

KEYWORDS = [
    "crop", "rice", "wheat", "maize", "groundnut",
    "fertilizer", "NPK", "nitrogen", "phosphorus",
    "potassium", "disease", "pest", "fungus",
    "irrigation", "soil", "seed", "management",
    "biofertilizer", "recommendation"
]

# Characters that deserve manual review.
WARNING_SYMBOLS = [" ", "□", "■", "ⓘ"]

report_rows = []

text_files = sorted(INPUT_DIR.glob("*.txt"))

if not text_files:
    print("No cleaned text files found.")

else:
    for file_path in text_files:

        print(f"Checking: {file_path.name}")

        text = file_path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        words = re.findall(r"\b[\w'-]+\b", text)

        page_markers = re.findall(
            r"---\s*Page\s+\d+\s*---",
            text,
            flags=re.IGNORECASE
        )

        blank_lines = sum(
            1 for line in text.splitlines()
            if not line.strip()
        )

        replacement_count = text.count("\ufffd")

        control_count = sum(
            1 for char in text
            if unicodedata.category(char) == "Cc"
            and char not in "\n\r\t"
        )

        warning_counts = {
            symbol: text.count(symbol)
            for symbol in WARNING_SYMBOLS
        }

        keyword_counts = {
            keyword: len(re.findall(
                re.escape(keyword),
                text,
                flags=re.IGNORECASE
            ))
            for keyword in KEYWORDS
        }

        report_rows.append({
            "Document": file_path.name,
            "Characters": len(text),
            "Words": len(words),
            "Page Markers": len(page_markers),
            "Blank Lines": blank_lines,
            "Replacement Characters": replacement_count,
            "Unusual Control Characters": control_count,
            "Warning Symbols": sum(warning_counts.values()),
            "Agricultural Keywords Found": sum(
                count > 0 for count in keyword_counts.values()
            ),
            "Keyword Counts": "; ".join(
                f"{key}: {value}"
                for key, value in keyword_counts.items()
            )
        })

    report_file = (
        OUTPUT_DIR / "AgriSathi_Quality_Report.csv"
    )

    with report_file.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as csvfile:

        writer = csv.DictWriter(
            csvfile,
            fieldnames=report_rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(report_rows)

    print("\nUPDATED QUALITY REPORT GENERATED")
    print(f"Documents analysed: {len(report_rows)}")
    print(f"Report saved at: {report_file}")

    print("\nSummary:")
    for row in report_rows:
        print(
            f"{row['Document']}: "
            f"{row['Words']} words | "
            f"Replacement characters: "
            f"{row['Replacement Characters']} | "
            f"Warning symbols: {row['Warning Symbols']}"
        )
