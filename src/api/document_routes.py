
from fastapi import (
    APIRouter,
    HTTPException,
    UploadFile,
    File,
    Depends
)

from pathlib import Path
from uuid import uuid4
from starlette.concurrency import run_in_threadpool
from openai import RateLimitError, APIConnectionError, APITimeoutError
import logging

from src.api.security import verify_api_key
from src.document_analyzer.document_analyzer import analyze_document


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/documents",
    tags=["Document Analysis"]
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPLOAD_DIR = PROJECT_ROOT / "data" / "documents" / "uploads"

MAX_FILE_SIZE = 5 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt"
}


@router.post("/analyze")
async def analyze_uploaded_document(
    file: UploadFile = File(...),
    authenticated: bool = Depends(verify_api_key)
):
    temporary_path = None

    try:
        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="Filename is required."
            )

        filename = Path(file.filename.replace("\\", "/")).name
        extension = Path(filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail="Only PDF, DOCX and TXT files are supported."
            )

        UPLOAD_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_path = UPLOAD_DIR / (
            f"{uuid4().hex}{extension}"
        )

        total_size = 0

        with temporary_path.open("xb") as output_file:
            while True:
                chunk = await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File size cannot exceed 5 MB."
                    )

                output_file.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        result = await run_in_threadpool(
            analyze_document,
            str(temporary_path)
        )

        return {
            "status": "success",
            "filename": filename,
            "analysis": result
        }

    except HTTPException:
        raise

    except RateLimitError:
        logger.exception("Document analysis provider rate limit")

        raise HTTPException(
            status_code=429,
            detail="AI provider quota or rate limit exceeded. Please try again later."
        )

    except (APIConnectionError, APITimeoutError):
        logger.exception("Document analysis provider connection error")

        raise HTTPException(
            status_code=503,
            detail="AI provider is temporarily unavailable. Please try again later."
        )

    except Exception:
        logger.exception("Document analysis failed")

        raise HTTPException(
            status_code=500,
            detail="Document analysis failed. Please try again."
        )

    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                logger.exception("Failed to remove temporary upload")

        await file.close()
