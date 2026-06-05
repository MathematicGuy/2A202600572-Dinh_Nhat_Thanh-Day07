from __future__ import annotations

import math
import re
import sys
import os
from abc import ABC, abstractmethod


class Chunker(ABC):
    """
    Abstract Base Class representing a general text chunking strategy.
    """

    @abstractmethod
    def chunk(self, text: str) -> list[str]:
        """
        Splits the given text into a list of chunks (strings).
        """
        pass


class FixedSizeChunker(Chunker):
    """
    Split text into fixed-size chunks with optional overlap.

    Rules:
        - Each chunk is at most chunk_size characters long.
        - Consecutive chunks share overlap characters.
        - The last chunk contains whatever remains.
        - If text is shorter than chunk_size, return [text].
    """

    def __init__(self, chunk_size: int = 500, overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        step = self.chunk_size - self.overlap
        chunks: list[str] = []
        for start in range(0, len(text), step):
            chunk = text[start : start + self.chunk_size]
            chunks.append(chunk)
            if start + self.chunk_size >= len(text):
                break
        return chunks


class SentenceChunker(Chunker):
    """
    Split text into chunks of at most max_sentences_per_chunk sentences.

    Sentence detection: split on ". ", "! ", "? " or ".\n".
    Strip extra whitespace from each chunk.
    """

    def __init__(self, max_sentences_per_chunk: int = 3) -> None:
        self.max_sentences_per_chunk = max(1, max_sentences_per_chunk)

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
            
        # Split using lookbehind to preserve sentence endings (. , ! , ? , .\n)
        raw_sentences = re.split(r'(?<=[.!?])\s+|(?<=\.)\n', text)
        sentences = [s.strip() for s in raw_sentences if s.strip()]
        
        chunks: list[str] = []
        for i in range(0, len(sentences), self.max_sentences_per_chunk):
            group = sentences[i : i + self.max_sentences_per_chunk]
            chunks.append(" ".join(group))
        return chunks


class RecursiveChunker(Chunker):
    """
    Recursively split text using separators in priority order.

    Default separator priority:
        ["\n\n", "\n", ". ", " ", ""]
    """

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(self, separators: list[str] | None = None, chunk_size: int = 500) -> None:
        self.separators = self.DEFAULT_SEPARATORS if separators is None else list(separators)
        self.chunk_size = chunk_size

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        return self._split(text, self.separators)

    def _split(self, current_text: str, remaining_separators: list[str]) -> list[str]:
        if len(current_text) <= self.chunk_size:
            return [current_text]

        if not remaining_separators:
            # Fall back to character splitting
            chunks = []
            for i in range(0, len(current_text), self.chunk_size):
                chunks.append(current_text[i : i + self.chunk_size])
            return chunks

        separator = remaining_separators[0]
        next_separators = remaining_separators[1:]

        # Split by current separator
        if separator == "":
            parts = list(current_text)
        else:
            parts = current_text.split(separator)

        chunks = []
        current_chunk = []
        current_len = 0

        for part in parts:
            if len(part) > self.chunk_size:
                # Flush current chunk first
                if current_chunk:
                    sep_str = separator if separator != "" else ""
                    chunks.append(sep_str.join(current_chunk))
                    current_chunk = []
                    current_len = 0
                # Recursively split the oversized part
                sub_chunks = self._split(part, next_separators)
                chunks.extend(sub_chunks)
            else:
                sep_len = len(separator) if current_chunk else 0
                if current_len + sep_len + len(part) > self.chunk_size:
                    # Flush
                    sep_str = separator if separator != "" else ""
                    chunks.append(sep_str.join(current_chunk))
                    current_chunk = [part]
                    current_len = len(part)
                else:
                    current_chunk.append(part)
                    current_len += sep_len + len(part)

        if current_chunk:
            sep_str = separator if separator != "" else ""
            chunks.append(sep_str.join(current_chunk))

        return chunks


class LateChunker(Chunker):
    """
    Wrapper mapping LateChunkingEmbedder to the standard Chunker interface.
    Imports from advance_chunking/late_chunking.py on demand.
    """

    def __init__(self, model_name: str = "jinaai/jina-embeddings-v2-small-en") -> None:
        # Dynamically append root folder path if needed
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if root_dir not in sys.path:
            sys.path.insert(0, root_dir)
            
        # Dynamically import to avoid dependency loading on normal chunking runs
        from advance_chunking.late_chunking import LateChunkingEmbedder
        self.embedder = LateChunkingEmbedder(model_name=model_name)

    def chunk(self, text: str) -> list[str]:
        chunks = self.embedder.chunk_text_by_sentences(text)
        return [c["text"] for c in chunks]


class PropositionChunker(Chunker):
    """
    Wrapper mapping PropositionGenerator to the standard Chunker interface.
    Imports from advance_chunking/proposition_chunking.py on demand.
    """

    def __init__(self, model_name: str = "llama-3.3-70b-versatile", temperature: float = 0.0) -> None:
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if root_dir not in sys.path:
            sys.path.insert(0, root_dir)
            
        from advance_chunking.proposition_chunking import PropositionGenerator
        self.generator = PropositionGenerator(model_name=model_name, temperature=temperature)

    def chunk(self, text: str) -> list[str]:
        return self.generator.generate(text)


class ArticleChunker(Chunker):
    """
    Split legal texts into chunks based on Article boundaries (e.g., 'Điều 1:', 'Điều 2.').
    """

    def __init__(self, pattern: str = r'(?i)(?:^|\n)(Điều\s+\d+[:.]?)') -> None:
        self.pattern = pattern

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        
        # Split text by Article headers but keep the delimiters
        parts = re.split(self.pattern, text)
        if len(parts) <= 1:
            return [text.strip()]
            
        chunks = []
        # First part might be chapter headers or preambles
        first_part = parts[0].strip()
        if first_part:
            chunks.append(first_part)
            
        # The split pattern matches will be at odd indices, content at even indices
        for i in range(1, len(parts), 2):
            header = parts[i].strip()
            content = parts[i+1].strip() if i+1 < len(parts) else ""
            chunks.append(f"{header}\n{content}".strip())
            
        return chunks


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def compute_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.

    cosine_similarity = dot(a, b) / (||a|| * ||b||)

    Returns 0.0 if either vector has zero magnitude.
    """
    dot_prod = _dot(vec_a, vec_b)
    mag_a = math.sqrt(sum(x * x for x in vec_a))
    mag_b = math.sqrt(sum(x * x for x in vec_b))
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0
    return dot_prod / (mag_a * mag_b)


class ChunkingStrategyComparator:
    """Run all built-in chunking strategies and compare their results."""

    def compare(self, text: str, chunk_size: int = 200) -> dict:
        fixed = FixedSizeChunker(chunk_size=chunk_size, overlap=0).chunk(text)
        sentence = SentenceChunker(max_sentences_per_chunk=3).chunk(text)
        recursive = RecursiveChunker(chunk_size=chunk_size).chunk(text)
        article = ArticleChunker().chunk(text)

        strategies = {
            'fixed_size': fixed,
            'by_sentences': sentence,
            'recursive': recursive,
            'article_based': article
        }

        result = {}
        for name, chunks in strategies.items():
            count = len(chunks)
            avg_length = sum(len(c) for c in chunks) / count if count > 0 else 0.0
            result[name] = {
                'count': count,
                'avg_length': avg_length,
                'chunks': chunks
            }
        return result
