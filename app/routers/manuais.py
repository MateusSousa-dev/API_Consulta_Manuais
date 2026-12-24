import shutil
import uuid
from pathlib import Path
from typing import Optional
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models.manual import Manual
from app.schemas.schemas import CategoriaEquipamento, ManualListResponse, ManualResponse
from app.services.pdf_parser import PDFParserService
from app.services.rag_engine import GeminiAuthOrAPIError, RAGEngineService

router = APIRouter(prefix="/api/v1/manuais", tags=["Manuais Técnicos"])


def get_gemini_key(
    x_gemini_api_key: str = Header(
        ...,
        alias="X-Gemini-Api-Key",
        description="Chave da API Google Gemini fornecida pelo usuário (BYOK).",
    )
) -> str:
    if not x_gemini_api_key or not x_gemini_api_key.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Cabeçalho X-Gemini-Api-Key é obrigatório.",
        )
    return x_gemini_api_key.strip()


@router.post(
    "",
    response_model=ManualResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Catalogar e indexar vetorialmente um manual técnico em PDF",
)
async def upload_e_indexar_manual(
    titulo: str = Form(..., min_length=3, max_length=255),
    fabricante: str = Form(..., min_length=2, max_length=120),
    modelo_equipamento: str = Form(..., min_length=1, max_length=120),
    categoria: CategoriaEquipamento = Form(...),
    arquivo: UploadFile = File(...),
    api_key: str = Depends(get_gemini_key),
    db: Session = Depends(get_db),
):
    if not arquivo.filename or not arquivo.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Apenas arquivos no formato PDF (.pdf) são aceitos.",
        )

    manual_id = str(uuid.uuid4())
    safe_filename = f"{manual_id}_{Path(arquivo.filename).name}"
    dest_path = Path(settings.PDF_STORAGE_DIR) / safe_filename

    try:
        # Salva PDF em disco validando tamanho máximo
        max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        bytes_written = 0
        with dest_path.open("wb") as buffer:
            while chunk := await arquivo.read(1024 * 1024):
                bytes_written += len(chunk)
                if bytes_written > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"O arquivo excede o limite de {settings.MAX_UPLOAD_SIZE_MB} MB.",
                    )
                buffer.write(chunk)

        # Extração paginada e chunking
        parser = PDFParserService()
        total_paginas, chunks = parser.extract_and_chunk(dest_path)

        novo_manual = Manual(
            id=manual_id,
            titulo=titulo.strip(),
            fabricante=fabricante.strip(),
            modelo_equipamento=modelo_equipamento.strip(),
            categoria=categoria.value,
            nome_arquivo=arquivo.filename,
            caminho_arquivo=str(dest_path),
            total_paginas=total_paginas,
            total_chunks=len(chunks),
            status_indexacao="CONCLUIDO",
        )

        # Indexação vetorial no ChromaDB com chave BYOK
        rag = RAGEngineService(gemini_api_key=api_key)
        rag.index_manual_chunks(novo_manual, chunks)

        db.add(novo_manual)
        db.commit()
        db.refresh(novo_manual)
        return novo_manual

    except HTTPException:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise
    except GeminiAuthOrAPIError as exc:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc
    except ValueError as exc:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except Exception as exc:
        db.rollback()
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erro interno ao processar manual: {str(exc)}",
        ) from exc


@router.get(
    "",
    response_model=ManualListResponse,
    summary="Listar manuais técnicos catalogados",
)
def listar_manuais(
    fabricante: Optional[str] = Query(default=None),
    modelo: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    query = db.query(Manual)
    if fabricante:
        query = query.filter(Manual.fabricante.ilike(f"%{fabricante}%"))
    if modelo:
        query = query.filter(Manual.modelo_equipamento.ilike(f"%{modelo}%"))

    itens = query.order_by(Manual.criado_em.desc()).all()
    return ManualListResponse(total=len(itens), itens=itens)


@router.get(
    "/{manual_id}",
    response_model=ManualResponse,
    summary="Obter detalhes de um manual específico",
)
def obter_manual(manual_id: str, db: Session = Depends(get_db)):
    manual = db.query(Manual).filter(Manual.id == manual_id).first()
    if not manual:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Manual técnico não encontrado.",
        )
    return manual


@router.delete(
    "/{manual_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Remover manual, arquivo PDF e vetores associados",
)
def remover_manual(manual_id: str, db: Session = Depends(get_db)):
    manual = db.query(Manual).filter(Manual.id == manual_id).first()
    if not manual:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Manual técnico não encontrado.",
        )

    pdf_path = Path(manual.caminho_arquivo)
    from app.database import get_chroma_collection

    collection = get_chroma_collection()
    collection.delete(where={"manual_id": manual_id})

    db.delete(manual)
    db.commit()

    if pdf_path.exists():
        pdf_path.unlink(missing_ok=True)
    return None
