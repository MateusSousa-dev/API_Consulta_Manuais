from pathlib import Path
from unittest.mock import patch
import fitz
import pytest
from fastapi.testclient import TestClient

from app.database import Base, engine
from app.main import app
from app.models.manual import HistoricoConsulta, Manual  # noqa: F401
from app.schemas.schemas import DiagnosticoEstruturado
from app.services.pdf_parser import PDFParserService

# O TestClient fora de context manager não executa o lifespan do main.py,
# então as tabelas precisam ser criadas aqui para o teste rodar em clone limpo.
Base.metadata.create_all(bind=engine)

client = TestClient(app)


def criar_pdf_teste(caminho: Path) -> Path:
    doc = fitz.open()
    pagina1 = doc.new_page()
    pagina1.insert_text(
        (50, 72),
        "Manual Inversor WEG CFW500\n"
        "Falha F0070: Sobrecorrente ou curto-circuito na saída.\n"
        "Causa provável: Curto entre fases U, V, W ou tempo de aceleração P0100 muito curto.",
    )
    pagina2 = doc.new_page()
    pagina2.insert_text(
        (50, 72),
        "Parâmetro P0100: Tempo de aceleração (0.1 a 999.9 segundos).\n"
        "Parâmetro P0101: Tempo de desaceleração.",
    )
    doc.save(caminho)
    doc.close()
    return caminho


def test_health_check():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "online"


def test_pdf_parser_extraction_and_chunking(tmp_path: Path):
    pdf_file = criar_pdf_teste(tmp_path / "cfw500.pdf")
    parser = PDFParserService(chunk_size=120, chunk_overlap=20)
    total_pages, chunks = parser.extract_and_chunk(pdf_file)

    assert total_pages == 2
    assert len(chunks) >= 2
    assert chunks[0].page_number == 1
    assert "F0070" in chunks[0].text


def test_upload_sem_header_byok_retorna_422_ou_401(tmp_path: Path):
    pdf_file = criar_pdf_teste(tmp_path / "teste_sem_chave.pdf")
    with pdf_file.open("rb") as f:
        res = client.post(
            "/api/v1/manuais",
            data={
                "titulo": "Manual CFW500",
                "fabricante": "WEG",
                "modelo_equipamento": "CFW500",
                "categoria": "Inversor de Frequência",
            },
            files={"arquivo": ("cfw500.pdf", f, "application/pdf")},
        )
    assert res.status_code == 422


@patch("app.services.rag_engine.RAGEngineService._embed_texts")
@patch("app.services.rag_engine.RAGEngineService.generate_diagnosis")
def test_fluxo_completo_indexacao_e_diagnostico(
    mock_generate, mock_embed, tmp_path: Path
):
    # Mock determinístico de embeddings (dimensão 4) e resposta estruturada do Gemini
    mock_embed.side_effect = lambda texts, task_type: [[0.1, 0.2, 0.3, 0.4] for _ in texts]
    mock_generate.return_value = DiagnosticoEstruturado(
        resumo_falha="Falha F0070 indica sobrecorrente na saída do inversor (Página 1).",
        causas_provaveis=["Curto-circuito entre fases U, V, W", "Tempo de aceleração P0100 muito baixo"],
        procedimento_verificacao=["Medir isolação dos cabos do motor", "Aumentar valor de P0100"],
        parametros_relacionados=["P0100"],
        nivel_criticidade="ALTA",
    )

    pdf_file = criar_pdf_teste(tmp_path / "cfw500_integracao.pdf")
    headers = {"X-Gemini-Api-Key": "AIzaSyFakeTestKeyForUnitTesting12345"}

    # 1. Upload e Indexação
    with pdf_file.open("rb") as f:
        upload_res = client.post(
            "/api/v1/manuais",
            headers=headers,
            data={
                "titulo": "Manual de Programação CFW500",
                "fabricante": "WEG",
                "modelo_equipamento": "CFW500",
                "categoria": "Inversor de Frequência",
            },
            files={"arquivo": ("cfw500.pdf", f, "application/pdf")},
        )

    assert upload_res.status_code == 201
    manual_data = upload_res.json()
    manual_id = manual_data["id"]
    assert manual_data["total_paginas"] == 2

    # 2. Consulta Diagnóstica
    diag_res = client.post(
        "/api/v1/consultas/diagnostico",
        headers=headers,
        json={
            "manual_id": manual_id,
            "codigo_falha": "F0070",
            "pergunta": "Inversor desarmando na partida do motor. O que verificar?",
            "top_k": 4,
        },
    )

    assert diag_res.status_code == 200
    body = diag_res.json()
    assert body["diagnostico"]["nivel_criticidade"] == "ALTA"
    assert any(f["relevancia"] == "busca_exata" for f in body["fontes"])

    # 3. Consulta Histórico
    hist_res = client.get(f"/api/v1/consultas/historico/{manual_id}")
    assert hist_res.status_code == 200
    assert len(hist_res.json()) == 1

    # 4. Remoção do Manual
    del_res = client.delete(f"/api/v1/manuais/{manual_id}")
    assert del_res.status_code == 204
