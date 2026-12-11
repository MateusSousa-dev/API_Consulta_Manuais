import json
import re
from typing import Any, Dict, List, Optional, Tuple
from google import genai
from google.genai import types
from google.genai.errors import APIError

from app.config import settings
from app.database import get_chroma_collection
from app.models.manual import Manual
from app.schemas.schemas import DiagnosticoEstruturado, TrechoCitado
from app.services.pdf_parser import TextChunk


class GeminiAuthOrAPIError(Exception):
    """Erro encapsulado de autenticação ou limite na API do Google Gemini."""


class RAGEngineService:
    """Orquestra embeddings BYOK, busca híbrida filtrada por manual_id e geração estruturada."""

    def __init__(self, gemini_api_key: str):
        if not gemini_api_key or len(gemini_api_key.strip()) < 10:
            raise GeminiAuthOrAPIError("Chave de API do Google Gemini ausente ou inválida.")
        # Instancia o cliente exclusivamente em memória para a requisição atual (BYOK)
        self.client = genai.Client(api_key=gemini_api_key.strip())
        self.collection = get_chroma_collection()

    def _embed_texts(self, texts: List[str], task_type: str) -> List[List[float]]:
        try:
            embeddings: List[List[float]] = []
            # Processa em lotes de 50 chunks para respeitar limites de payload da API
            batch_size = 50
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                response = self.client.models.embed_content(
                    model=settings.GEMINI_EMBEDDING_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                for emb in response.embeddings:
                    embeddings.append(emb.values)
            return embeddings
        except APIError as exc:
            raise GeminiAuthOrAPIError(
                f"Falha na API do Gemini ao gerar embeddings (verifique sua API Key): {exc.message}"
            ) from exc

    def index_manual_chunks(self, manual: Manual, chunks: List[TextChunk]) -> int:
        texts = [c.text for c in chunks]
        vectors = self._embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

        ids = [f"{manual.id}_chunk_{c.chunk_index}" for c in chunks]
        metadatas = [
            {
                "manual_id": manual.id,
                "fabricante": manual.fabricante,
                "modelo": manual.modelo_equipamento,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
            }
            for c in chunks
        ]

        self.collection.add(
            ids=ids,
            embeddings=vectors,
            documents=texts,
            metadatas=metadatas,
        )
        return len(chunks)

    def delete_manual_vectors(self, manual_id: str) -> None:
        self.collection.delete(where={"manual_id": manual_id})

    @staticmethod
    def _extract_candidate_codes(pergunta: str, codigo_falha: Optional[str]) -> List[str]:
        codes: List[str] = []
        if codigo_falha and codigo_falha.strip():
            codes.append(codigo_falha.strip())

        # Captura códigos industriais típicos na pergunta (ex: F0001, A0503, E.OC1, Err-12, P0100)
        pattern = r"\b(?:[A-Za-z]{1,4}[-.]?\d{1,5}[A-Za-z0-9]*)\b"
        for match in re.findall(pattern, pergunta):
            if match not in codes and len(match) >= 2:
                codes.append(match)
        return codes

    def retrieve_context(
        self,
        manual_id: str,
        pergunta: str,
        codigo_falha: Optional[str],
        top_k: int,
    ) -> List[TrechoCitado]:
        selected: Dict[str, TrechoCitado] = {}

        # 1. Busca Lexical Exata por código de falha/parâmetro dentro do manual_id
        candidate_codes = self._extract_candidate_codes(pergunta, codigo_falha)
        for code in candidate_codes:
            exact_hits = self.collection.get(
                where={"manual_id": manual_id},
                where_document={"$contains": code},
                include=["documents", "metadatas"],
            )
            docs = exact_hits.get("documents") or []
            metas = exact_hits.get("metadatas") or []
            ids = exact_hits.get("ids") or []

            for doc_id, doc_text, meta in zip(ids, docs, metas):
                if doc_id not in selected and len(selected) < max(2, top_k // 2):
                    selected[doc_id] = TrechoCitado(
                        pagina=int(meta["page_number"]),
                        chunk_index=int(meta["chunk_index"]),
                        relevancia="busca_exata",
                        conteudo=doc_text,
                    )

        # 2. Busca Vetorial Semântica filtrada estritamente pelo manual_id
        query_text = f"Código: {codigo_falha}. {pergunta}" if codigo_falha else pergunta
        query_vector = self._embed_texts([query_text], task_type="RETRIEVAL_QUERY")[0]

        semantic_hits = self.collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where={"manual_id": manual_id},
            include=["documents", "metadatas"],
        )

        s_ids = (semantic_hits.get("ids") or [[]])[0]
        s_docs = (semantic_hits.get("documents") or [[]])[0]
        s_metas = (semantic_hits.get("metadatas") or [[]])[0]

        for doc_id, doc_text, meta in zip(s_ids, s_docs, s_metas):
            if doc_id not in selected and len(selected) < top_k:
                selected[doc_id] = TrechoCitado(
                    pagina=int(meta["page_number"]),
                    chunk_index=int(meta["chunk_index"]),
                    relevancia="similaridade_semantica",
                    conteudo=doc_text,
                )

        # Ordena por página para leitura coerente
        return sorted(selected.values(), key=lambda x: (x.pagina, x.chunk_index))

    def generate_diagnosis(
        self,
        manual: Manual,
        pergunta: str,
        codigo_falha: Optional[str],
        trechos: List[TrechoCitado],
    ) -> DiagnosticoEstruturado:
        if not trechos:
            return DiagnosticoEstruturado(
                resumo_falha="Nenhuma evidência técnica encontrada no manual indexado para esta consulta.",
                causas_provaveis=["Código ou sintoma não consta nas páginas indexadas deste manual."],
                procedimento_verificacao=[
                    "Verifique se o modelo do equipamento corresponde exatamente ao manual selecionado.",
                    "Confirme a grafia exata do código exibido na IHM.",
                ],
                parametros_relacionados=[],
                nivel_criticidade="INDETERMINADA",
            )

        contexto_formatado = "\n\n---\n\n".join(
            [f"[Página {t.pagina} | Origem: {t.relevancia}]\n{t.conteudo}" for t in trechos]
        )

        system_instruction = (
            "Você é um Engenheiro de Automação Industrial e Manutenção Sênior. "
            "Responda EXCLUSIVAMENTE com base nos trechos fornecidos do manual técnico. "
            "Nunca invente parâmetros, códigos ou procedimentos que não estejam no contexto. "
            "Cite as páginas relevantes nas explicações. "
            "Se o contexto não tiver informação suficiente, declare explicitamente."
        )

        prompt = (
            f"EQUIPAMENTO: {manual.fabricante} - {manual.modelo_equipamento} ({manual.categoria})\n"
            f"MANUAL: {manual.titulo}\n"
            f"CÓDIGO DE FALHA INFORMADO: {codigo_falha or 'Não informado'}\n"
            f"PERGUNTA / SINTOMA DO TÉCNICO: {pergunta}\n\n"
            f"TRECHOS DO MANUAL TÉCNICO:\n{contexto_formatado}"
        )

        try:
            response = self.client.models.generate_content(
                model=settings.GEMINI_GENERATION_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_schema=DiagnosticoEstruturado,
                ),
            )
            payload: Dict[str, Any] = json.loads(response.text)
            return DiagnosticoEstruturado(**payload)
        except APIError as exc:
            raise GeminiAuthOrAPIError(
                f"Erro na geração de diagnóstico via Gemini: {exc.message}"
            ) from exc
