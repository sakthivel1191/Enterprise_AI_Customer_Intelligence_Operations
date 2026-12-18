
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi.errors import RateLimitExceeded
from slowapi import _rate_limit_exceeded_handler

from src.api.rate_limiter import limiter

from src.api.agent_routes import router as agent_router
from src.api.document_routes import router as document_router
from src.api.prediction_routes import router as prediction_router
from src.api.search_routes import router as search_router
from src.api.chat_routes import router as chat_router
from src.api.history_routes import router as history_router
from src.api.approval_routes import router as approval_router
from src.api.usage_routes import router as usage_router

from src.database.init_db import initialize_database


database_status = {
    "status": "not_initialized",
    "message": "Database initialization has not started."
}


@asynccontextmanager
async def lifespan(app: FastAPI):

    global database_status

    database_status = initialize_database()

    if database_status["status"] != "success":
        raise RuntimeError(
            "Application startup failed: PostgreSQL initialization failed."
        )

    yield


app = FastAPI(
    title="Enterprise AI Customer Intelligence Platform",
    description="AI-powered customer intelligence and operations API",
    version="1.0.0",
    lifespan=lifespan
)

app.state.limiter = limiter

app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5500",
        "http://127.0.0.1:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

app.include_router(agent_router)
app.include_router(document_router)
app.include_router(prediction_router)
app.include_router(search_router)
app.include_router(chat_router)
app.include_router(history_router)
app.include_router(approval_router)
app.include_router(usage_router)


@app.get("/")
def home():

    return {
        "message": "Enterprise AI Platform is running"
    }


@app.get("/health")
def health_check():

    is_healthy = database_status["status"] == "success"

    return {
        "status": "healthy" if is_healthy else "unhealthy",
        "application": "Enterprise AI Platform",
        "database": database_status["status"],
        "database_message": (
            database_status["message"]
            if is_healthy
            else "Database is unavailable."
        )
    }
