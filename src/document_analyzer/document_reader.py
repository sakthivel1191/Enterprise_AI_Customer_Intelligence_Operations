
from pathlib import Path

import pymupdf
from docx import Document


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENT_FOLDER = PROJECT_ROOT / "data" / "documents"

MAX_DOCUMENT_SIZE = 5 * 1024 * 1024
MAX_EXTRACTED_CHARACTERS = 500_000


def read_pdf(file_path):
    content = []

    try:
        with pymupdf.open(file_path) as pdf:
            if pdf.is_encrypted:
                raise ValueError("Encrypted PDF documents are not supported.")

            if len(pdf) == 0:
                raise ValueError("PDF document contains no pages.")

            for page_number, page in enumerate(pdf, start=1):
                page_text = page.get_text("text")

                if page_text.strip():
                    content.append(
                        f"\nPage {page_number}\n{page_text}"
                    )

    except ValueError:
        raise

    except Exception as error:
        raise ValueError("Unable to read the PDF document.") from error

    return "\n".join(content)


def read_word(file_path):
    try:
        document = Document(file_path)

        content = []

        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                content.append(paragraph.text)

        for table in document.tables:
            for row in table.rows:
                row_text = " | ".join(
                    cell.text.strip()
                    for cell in row.cells
                )

                if row_text.strip():
                    content.append(row_text)

        return "\n".join(content)

    except Exception as error:
        raise ValueError("Unable to read the DOCX document.") from error


def read_text(file_path):
    try:
        with open(file_path, "r", encoding="utf-8-sig") as file:
            return file.read()

    except UnicodeDecodeError as error:
        raise ValueError("Text document must use UTF-8 encoding.") from error


def read_document(file_path):
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError("Document file was not found.")

    extension = file_path.suffix.lower()

    if extension not in {".pdf", ".docx", ".txt"}:
        raise ValueError(
            "Unsupported document format. Use PDF, DOCX or TXT."
        )

    file_size = file_path.stat().st_size

    if file_size == 0:
        raise ValueError("Document file is empty.")

    if file_size > MAX_DOCUMENT_SIZE:
        raise ValueError("Document size cannot exceed 5 MB.")

    if extension == ".pdf":
        extracted_text = read_pdf(file_path)

    elif extension == ".docx":
        extracted_text = read_word(file_path)

    else:
        extracted_text = read_text(file_path)

    extracted_text = extracted_text.strip()

    if not extracted_text:
        raise ValueError("No readable text found in the document.")

    if len(extracted_text) > MAX_EXTRACTED_CHARACTERS:
        raise ValueError("Extracted document text exceeds the allowed limit.")

    return extracted_text


if __name__ == "__main__":
    sample_file = DOCUMENT_FOLDER / "sample_resume.txt"

    extracted_text = read_document(sample_file)

    print("DOCUMENT READING SUCCESSFUL")
    print("=" * 40)
    print(extracted_text)

    print("\nTotal characters:", len(extracted_text))
