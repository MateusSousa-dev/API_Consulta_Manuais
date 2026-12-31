from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.database import Base, engine
from app.routers import consultas, manuais


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_directories()
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "API RESTful open source para catalogação, indexação vetorial e diagnóstico técnico "
        "em manuais industriais (Inversores, Servo Drivers, Motores e CLPs) usando Google Gemini (BYOK)."
    ),
    lifespan=lifespan,
)

# Segurança CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Gemini-Api-Key"],
)


# Exception Handlers Globais (Garantem respostas 100% JSON e sem vazamento de stacktrace/chaves)
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "erro": "Erro de validação nos parâmetros enviados.",
            "detalhe": exc.errors(),
        },
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "erro": "Erro interno inesperado no servidor.",
            "detalhe": "Consulte os logs da aplicação para mais detalhes.",
        },
    )


app.include_router(manuais.router)
app.include_router(consultas.router)


@app.get("/health", tags=["Saúde"])
def health_check():
    return {
        "status": "online",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
    }
