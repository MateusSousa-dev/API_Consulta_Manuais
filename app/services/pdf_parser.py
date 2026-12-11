import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import fitz  # PyMuPDF

from app.config import settings


@dataclass
class TextChunk:
    chunk_index: int
    page_number: int
    text: str


class PDFParserService:
    """Extrai texto paginado de manuais técnicos e gera chunks com overlap."""

    def __init__(
        self,
        chunk_size: int = settings.CHUNK_SIZE,
        chunk_overlap: int = settings.CHUNK_OVERLAP,
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap deve ser menor que chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @staticmethod
    def _clean_text(raw_text: str) -> str:
        # Preserva quebras de linha estruturais (tabelas de falhas/parâmetros),
        # removendo apenas espaços redundantes e linhas vazias excessivas.
        text = re.sub(r"[ \t]+", " ", raw_text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def extract_and_chunk(self, pdf_path: Path) -> Tuple[int, List[TextChunk]]:
        if not pdf_path.exists():
            raise FileNotFoundError(f"Arquivo PDF não encontrado: {pdf_path}")

        chunks: List[TextChunk] = []
        chunk_counter = 0

        with fitz.open(pdf_path) as doc:
            total_pages = len(doc)
            if total_pages == 0:
                raise ValueError("O PDF enviado não possui páginas.")

            for page_idx in range(total_pages):
                page = doc[page_idx]
                page_number = page_idx + 1
                cleaned = self._clean_text(page.get_text("text"))

                if not cleaned:
                    continue

                page_chunks = self._split_page_text(cleaned)
                for segment in page_chunks:
                    chunks.append(
                        TextChunk(
                            chunk_index=chunk_counter,
                            page_number=page_number,
                            text=segment,
                        )
                    )
                    chunk_counter += 1

        if not chunks:
            raise ValueError(
                "Nenhum texto extraível encontrado no PDF. Verifique se o arquivo não é apenas imagem digitalizada sem OCR."
            )

        return total_pages, chunks

    def _split_page_text(self, text: str) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text]

        segments: List[str] = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + self.chunk_size, text_length)

            # Tenta quebrar em fronteira natural (quebra de linha ou ponto final)
            if end < text_length:
                newline_break = text.rfind("\n", start + self.chunk_overlap, end)
                space_break = text.rfind(" ", start + self.chunk_overlap, end)
                if newline_break != -1:
                    end = newline_break
                elif space_break != -1:
                    end = space_break

            segment = text[start:end].strip()
            if segment:
                segments.append(segment)

            if end >= text_length:
                break

            start = max(end - self.chunk_overlap, start + 1)

        return segments
