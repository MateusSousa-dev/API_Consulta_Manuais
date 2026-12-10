import uuid
from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from app.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Manual(Base):
    __tablename__ = "manuais"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    titulo = Column(String(255), nullable=False, index=True)
    fabricante = Column(String(120), nullable=False, index=True)
    modelo_equipamento = Column(String(120), nullable=False, index=True)
    categoria = Column(String(80), nullable=False)  # Inversor, Servo, Motor, CLP
    nome_arquivo = Column(String(255), nullable=False)
    caminho_arquivo = Column(String(500), nullable=False)
    total_paginas = Column(Integer, nullable=False, default=0)
    total_chunks = Column(Integer, nullable=False, default=0)
    status_indexacao = Column(String(30), nullable=False, default="CONCLUIDO")
    criado_em = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    consultas = relationship(
        "HistoricoConsulta",
        back_populates="manual",
        cascade="all, delete-orphan",
    )


class HistoricoConsulta(Base):
    __tablename__ = "historico_consultas"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    manual_id = Column(
        String(36),
        ForeignKey("manuais.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    pergunta = Column(Text, nullable=False)
    codigo_falha_informado = Column(String(80), nullable=True)
    resposta_diagnostico = Column(Text, nullable=False)
    paginas_referenciadas = Column(String(255), nullable=True)
    criado_em = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    manual = relationship("Manual", back_populates="consultas")
