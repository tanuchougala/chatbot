
import re
from pathlib import Path

# Main project folder
project_folder = Path(__file__).parent

# Input folder: OCR extracted text
input_folder = (
    project_folder
    / "03_Data_Preprocessing"
    / "03_OCR_Extracted_Text"
)

# Output folder: cleaned text
output_folder = (
    project_folder
    / "03_Data_Preprocessing"
    / "04_Cleaned_Text"
)

# Create output folder
output_folder.mkdir(parents=True, exist_ok=True)

# Find all text files
text_files = sorted(input_folder.glob("*.txt"))

if not text_files:
    print("No text files found in the input folder.")

else:
    for file_path in text_files:

        print(f"\nCleaning: {file_path.name}")

        try:
            text = file_path.read_text(encoding="utf-8")

            # Remove invisible formatting characters
            text = text.replace("\ufeff", "")
            text = text.replace("\u200b", "")
            text = text.replace("\u00ad", "")

            # Standardise line endings
            text = text.replace("\r\n", "\n")
            text = text.replace("\r", "\n")

            # Remove unnecessary spaces and tabs
            lines = text.split("\n")
            cleaned_lines = []

            for line in lines:
                line = re.sub(r"[ \t]+", " ", line)
                line = line.strip()
                cleaned_lines.append(line)

            # Preserve line breaks but limit excessive blank lines
            cleaned_text = "\n".join(cleaned_lines)
            cleaned_text = re.sub(
                r"\n{3,}",
                "\n\n",
                cleaned_text
            )

            cleaned_text = cleaned_text.strip()

            # Save cleaned text separately
            output_file = (
                output_folder / file_path.name
            )

            output_file.write_text(
                cleaned_text,
                encoding="utf-8"
            )

            print(f"Original characters: {len(text)}")
            print(f"Cleaned characters: {len(cleaned_text)}")
            print(f"Saved: {output_file.name}")

        except Exception as error:
            print(f"Error: {error}")

    print("\nData cleaning completed!")
