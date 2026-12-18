
from pathlib import Path
import csv
import logging

import pymupdf
from docx import Document


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENT_FOLDER = PROJECT_ROOT / "data" / "documents"

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".csv"
}

logger = logging.getLogger(__name__)


def load_pdf(file_path):
    content = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text().strip()

            if text:
                content.append({
                    "text": text,
                    "page": page_number
                })

    return content


def load_docx(file_path):
    document = Document(file_path)

    content = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if text:
            content.append(text)

    for table in document.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip()
                for cell in row.cells
            )

            if row_text.strip():
                content.append(row_text)

    combined_text = "\n".join(content).strip()

    if not combined_text:
        return []

    return [{
        "text": combined_text,
        "page": None
    }]


def load_txt(file_path):
    with open(
        file_path,
        "r",
        encoding="utf-8-sig"
    ) as file:
        text = file.read().strip()

    if not text:
        return []

    return [{
        "text": text,
        "page": None
    }]


def load_csv(file_path):
    rows = []

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            return []

        for row in reader:
            values = []

            for key, value in row.items():
                if key is None:
                    continue

                clean_key = str(key).strip()

                clean_value = (
                    str(value).strip()
                    if value is not None
                    else ""
                )

                if clean_key and clean_value:
                    values.append(
                        f"{clean_key}: {clean_value}"
                    )

            row_text = ", ".join(values)

            if row_text:
                rows.append({
                    "text": row_text,
                    "page": None
                })

    return rows


def load_document(file_path):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Document not found: {file_path}"
        )

    if not file_path.is_file():
        raise ValueError(
            f"Path is not a file: {file_path}"
        )

    extension = file_path.suffix.lower()

    loaders = {
        ".pdf": load_pdf,
        ".docx": load_docx,
        ".txt": load_txt,
        ".csv": load_csv
    }

    loader = loaders.get(extension)

    if loader is None:
        raise ValueError(
            f"Unsupported document format: {extension}"
        )

    try:
        return loader(file_path)

    except Exception as error:
        raise RuntimeError(
            f"Failed to load document {file_path.name}: {error}"
        ) from error


def load_all_documents():
    if not DOCUMENT_FOLDER.exists():
        logger.warning(
            "Document folder does not exist: %s",
            DOCUMENT_FOLDER
        )
        return []

    documents = []

    file_paths = sorted(
        file_path
        for file_path in DOCUMENT_FOLDER.rglob("*")
        if (
            file_path.is_file()
            and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
            and not file_path.name.startswith("~$")
            and not file_path.name.startswith(".")
        )
    )

    successful_files = 0
    skipped_files = 0

    for file_path in file_paths:
        try:
            sections = load_document(file_path)

            if not sections:
                logger.warning(
                    "No readable content found in: %s",
                    file_path.name
                )
                skipped_files += 1
                continue

            loaded_sections = 0

            for item in sections:
                text = item.get("text", "").strip()

                if not text:
                    continue

                documents.append({
                    "text": text,
                    "metadata": {
                        "source": str(
                            file_path.relative_to(PROJECT_ROOT)
                        ),
                        "page": item.get("page"),
                        "file_type": file_path.suffix.lower()
                    }
                })

                loaded_sections += 1

            if loaded_sections > 0:
                successful_files += 1
            else:
                skipped_files += 1

        except Exception:
            logger.exception(
                "Skipping document because loading failed: %s",
                file_path.name
            )
            skipped_files += 1

    logger.info(
        "Document ingestion completed | "
        "Files found: %s | Successful: %s | "
        "Skipped: %s | Sections: %s",
        len(file_paths),
        successful_files,
        skipped_files,
        len(documents)
    )

    return documents


if __name__ == "__main__":
    documents = load_all_documents()

    print("DOCUMENT LOADING COMPLETED")
    print("=" * 45)

    print("Total document sections:", len(documents))

    for document in documents[:5]:
        print("\nSource:", document["metadata"]["source"])
        print("Page:", document["metadata"]["page"])
        print("Text:", document["text"][:200])
