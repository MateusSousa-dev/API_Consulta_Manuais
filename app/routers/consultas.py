from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.manual import HistoricoConsulta, Manual
from app.routers.manuais import get_gemini_key
from app.schemas.schemas import (
    ConsultaRequest,
    ConsultaResponse,
    HistoricoItemResponse,
)
from app.services.rag_engine import GeminiAuthOrAPIError, RAGEngineService

router = APIRouter(prefix="/api/v1/consultas", tags=["Diagnóstico RAG"])


@router.post(
    "/diagnostico",
    response_model=ConsultaResponse,
    summary="Executar diagnóstico técnico em um manual via RAG híbrido + Gemini",
)
def consultar_diagnostico(
    payload: ConsultaRequest,
    api_key: str = Depends(get_gemini_key),
    db: Session = Depends(get_db),
):
    manual = db.query(Manual).filter(Manual.id == payload.manual_id).first()
    if not manual:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Manual com ID '{payload.manual_id}' não encontrado.",
        )

    try:
        rag = RAGEngineService(gemini_api_key=api_key)
        trechos = rag.retrieve_context(
            manual_id=manual.id,
            pergunta=payload.pergunta,
            codigo_falha=payload.codigo_falha,
            top_k=payload.top_k,
        )
        diagnostico = rag.generate_diagnosis(
            manual=manual,
            pergunta=payload.pergunta,
            codigo_falha=payload.codigo_falha,
            trechos=trechos,
        )

        paginas_unicas = sorted({str(t.pagina) for t in trechos}, key=int)
        historico = HistoricoConsulta(
            manual_id=manual.id,
            pergunta=payload.pergunta,
            codigo_falha_informado=payload.codigo_falha,
            resposta_diagnostico=diagnostico.model_dump_json(),
            paginas_referenciadas=",".join(paginas_unicas),
        )
        db.add(historico)
        db.commit()
        db.refresh(historico)

        return ConsultaResponse(
            consulta_id=historico.id,
            manual_id=manual.id,
            equipamento=f"{manual.fabricante} {manual.modelo_equipamento}",
            pergunta=payload.pergunta,
            codigo_falha=payload.codigo_falha,
            diagnostico=diagnostico,
            fontes=trechos,
            criado_em=historico.criado_em,
        )

    except GeminiAuthOrAPIError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erro ao executar diagnóstico: {str(exc)}",
        ) from exc


@router.get(
    "/historico/{manual_id}",
    response_model=List[HistoricoItemResponse],
    summary="Listar histórico de diagnósticos de um manual",
)
def listar_historico_manual(manual_id: str, db: Session = Depends(get_db)):
    manual = db.query(Manual).filter(Manual.id == manual_id).first()
    if not manual:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Manual técnico não encontrado.",
        )

    return (
        db.query(HistoricoConsulta)
        .filter(HistoricoConsulta.manual_id == manual_id)
        .order_by(HistoricoConsulta.criado_em.desc())
        .all()
    )
