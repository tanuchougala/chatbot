
import fitz
from pathlib import Path

# Project directory
project_folder = Path(__file__).parent

# Input and output folders
input_folder = (
    project_folder
    / "03_Data_Preprocessing"
    / "02_OCR_Searchable_PDFs"
)

output_folder = (
    project_folder
    / "03_Data_Preprocessing"
    / "03_OCR_Extracted_Text"
)

# Create output folder
output_folder.mkdir(parents=True, exist_ok=True)

# Find all OCR PDFs
pdf_files = sorted(input_folder.glob("*.pdf"))

if not pdf_files:
    print("No OCR PDFs found!")
else:
    for pdf_file in pdf_files:

        print(f"\nProcessing: {pdf_file.name}")

        try:
            document = fitz.open(pdf_file)
            extracted_pages = []
            empty_pages = []

            for page_number, page in enumerate(document, start=1):

                page_text = page.get_text("text").strip()

                if not page_text:
                    empty_pages.append(page_number)

                extracted_pages.append(
                    f"\n--- Page {page_number} ---\n"
                    f"{page_text}"
                )

            output_file = (
                output_folder / f"{pdf_file.stem}.txt"
            )

            final_text = "\n".join(extracted_pages)

            output_file.write_text(
                final_text,
                encoding="utf-8"
            )

            print(f"Pages: {len(document)}")
            print(f"Characters: {len(final_text)}")
            print(f"Empty pages: {len(empty_pages)}")
            print(f"Saved: {output_file.name}")

            if empty_pages:
                print("Check pages:", empty_pages[:20])
            else:
                print("All pages contain extracted text.")

            document.close()

        except Exception as error:
            print(f"ERROR: {error}")

    print("\nOCR text extraction completed!")
