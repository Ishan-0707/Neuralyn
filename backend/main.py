from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError, ResponseValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from api.chat import projects_router, router as chat_router
from database.postgres import verify_database_schema

from utils.config import settings
from utils.logger import logger
from utils.request_limits import RequestBodyLimitMiddleware

docs_enabled = settings.ENVIRONMENT != "production"


@asynccontextmanager
async def lifespan(application: FastAPI):
    verify_database_schema()
    yield


app = FastAPI(

    title="Neuralyn AI",

    description="Production Multi-Agent AI System",

    version="1.0.0",
    docs_url="/docs" if docs_enabled else None,
    redoc_url="/redoc" if docs_enabled else None,
    openapi_url="/openapi.json" if docs_enabled else None,
    lifespan=lifespan,

)

app.add_middleware(
    RequestBodyLimitMiddleware,
    max_body_bytes=settings.MAX_REQUEST_BODY_BYTES,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.FRONTEND_ORIGINS),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
    expose_headers=["Retry-After"],
)


@app.middleware("http")
async def production_security_headers(request: Request, call_next):
    response = await call_next(request)
    if settings.ENVIRONMENT == "production":
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.exception_handler(RequestValidationError)
async def safe_validation_error(request: Request, error: RequestValidationError):
    logger.warning("Request validation failed.")
    details = [
        {
            "loc": item.get("loc", []),
            "msg": item.get("msg", "Invalid value."),
            "type": item.get("type", "value_error"),
        }
        for item in error.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": details})


@app.exception_handler(ResponseValidationError)
async def safe_response_validation_error(request: Request, error: ResponseValidationError):
    logger.error("Response validation failed.")
    return JSONResponse(status_code=500, content={"detail": "Response could not be generated safely."})


@app.exception_handler(SQLAlchemyError)
async def safe_database_error(request: Request, error: SQLAlchemyError):
    logger.error("Database request failed (%s).", type(error).__name__)
    return JSONResponse(status_code=503, content={"detail": "Database service is temporarily unavailable."})


app.include_router(

    chat_router,

    prefix="/chat",

    tags=["Chat"]

)

app.include_router(projects_router)


@app.get("/")
def home():

    return {

        "status": "running",

        "project": "Neuralyn AI"

    }


@app.get("/health")
def health():
    return {"status": "ok", "project": "Neuralyn AI"}


@app.get("/ready")
def ready():
    try:
        verify_database_schema()
    except Exception:
        raise HTTPException(status_code=503, detail="Database schema is not at the required migration revision.")
    return {"status": "ready", "project": "Neuralyn AI"}