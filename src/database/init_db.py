
import logging

from sqlalchemy import text

from src.database.connection import engine, Base
from src.database.models import Conversation, ChatMessage


logger = logging.getLogger(__name__)


def initialize_database():
    try:
        with engine.begin() as connection:
            connection.execute(text("SELECT 1"))

        Base.metadata.create_all(
            bind=engine
        )

        return {
            "status": "success",
            "message": "Database initialized successfully."
        }

    except Exception:
        logger.exception("Database initialization failed")

        return {
            "status": "error",
            "message": "Database initialization failed. Check the database connection and configuration."
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    result = initialize_database()

    print("Initialization result:", result["status"])
    print(result["message"])

    if result["status"] != "success":
        raise SystemExit(1)
