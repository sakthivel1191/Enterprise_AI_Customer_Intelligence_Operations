
import os
import secrets

from dotenv import load_dotenv
from fastapi import Header, HTTPException

load_dotenv()

API_KEY = os.getenv("API_KEY")


def verify_api_key(
    x_api_key: str = Header(default=None)
):

    if not API_KEY or not API_KEY.strip():

        raise HTTPException(
            status_code=500,
            detail="API key is not configured on the server."
        )

    if not x_api_key:

        raise HTTPException(
            status_code=401,
            detail="Missing API key."
        )

    if not secrets.compare_digest(
        x_api_key,
        API_KEY
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid API key."
        )

    return True
