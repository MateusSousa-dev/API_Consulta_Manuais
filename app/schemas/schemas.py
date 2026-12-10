from datetime import datetime
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field


class CategoriaEquipamento(str, Enum):
    INVERSOR = "Inversor de Frequência"
    SERVO = "Servo Driver"
    MOTOR = "Motor Elétrico"
    CLP = "CLP / Controlador"
    OUTRO = "Outro Equipamento"


class ManualResponse(BaseModel):
    id: str
    titulo: str
    fabricante: str
    modelo_equipamento: str
    categoria: str
    nome_arquivo: str
    total_paginas: int
    total_chunks: int
    status_indexacao: str
    criado_em: datetime

    model_config = ConfigDict(from_attributes=True)


class ManualListResponse(BaseModel):
    total: int
    itens: List[ManualResponse]


class ConsultaRequest(BaseModel):
    manual_id: str = Field(..., description="UUID do manual técnico catalogado.")
    pergunta: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Sintoma operacional, dúvida de parametrização ou descrição da falha.",
    )
    codigo_falha: Optional[str] = Field(
        default=None,
        max_length=80,
        description="Código exato de alarme/falha exibido na IHM (ex: F0001, AL-16, E.OC1).",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=15,
        description="Quantidade máxima de trechos recuperados do manual.",
    )


class TrechoCitado(BaseModel):
    pagina: int
    chunk_index: int
    relevancia: str = Field(..., description="Origem: 'busca_exata' ou 'similaridade_semantica'")
    conteudo: str


class DiagnosticoEstruturado(BaseModel):
    resumo_falha: str
    causas_provaveis: List[str]
    procedimento_verificacao: List[str]
    parametros_relacionados: List[str]
    nivel_criticidade: str


class ConsultaResponse(BaseModel):
    consulta_id: str
    manual_id: str
    equipamento: str
    pergunta: str
    codigo_falha: Optional[str]
    diagnostico: DiagnosticoEstruturado
    fontes: List[TrechoCitado]
    criado_em: datetime


class HistoricoItemResponse(BaseModel):
    id: str
    manual_id: str
    pergunta: str
    codigo_falha_informado: Optional[str]
    resposta_diagnostico: str
    paginas_referenciadas: Optional[str]
    criado_em: datetime

    model_config = ConfigDict(from_attributes=True)


class ErrorResponse(BaseModel):
    erro: str
    detalhe: str
