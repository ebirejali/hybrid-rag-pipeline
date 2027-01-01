from typing import Protocol

import numpy as np

from hybrid_rag.documents import Chunk


class VectorStore(Protocol):
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def search(self, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]: ...


class InMemoryVectorStore:
    """Brute-force cosine search. Default for local runs and tests."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.matrix: np.ndarray | None = None

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.chunks.extend(chunks)
        self.matrix = vectors if self.matrix is None else np.vstack([self.matrix, vectors])

    def search(self, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if self.matrix is None:
            return []
        sims = self.matrix @ vector
        idx = np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in idx]


class PgVectorStore:
    """Postgres + pgvector backend. Requires the 'pgvector' extra and a running database."""

    def __init__(self, dsn: str, dim: int, table: str = "rag_chunks") -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        self.table = table
        self.conn = psycopg.connect(dsn, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute(
            f"""CREATE TABLE IF NOT EXISTS {table} (
                chunk_id TEXT PRIMARY KEY, doc_id TEXT, source TEXT, section TEXT,
                position INT, text TEXT, embedding vector({dim}))"""
        )
        self.conn.execute(
            f"CREATE INDEX IF NOT EXISTS {table}_embedding_idx ON {table} USING hnsw (embedding vector_cosine_ops)"
        )

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        with self.conn.cursor() as cur:
            for c, v in zip(chunks, vectors):
                cur.execute(
                    f"""INSERT INTO {self.table} (chunk_id, doc_id, source, section, position, text, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (chunk_id) DO UPDATE SET text = EXCLUDED.text, embedding = EXCLUDED.embedding""",
                    (c.chunk_id, c.doc_id, c.source, c.section, c.position, c.text, np.asarray(v)),
                )

    def search(self, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        rows = self.conn.execute(
            f"""SELECT chunk_id, doc_id, source, section, position, text, 1 - (embedding <=> %s) AS score
                FROM {self.table} ORDER BY embedding <=> %s LIMIT %s""",
            (np.asarray(vector), np.asarray(vector), k),
        ).fetchall()
        return [
            (Chunk(chunk_id=r[0], doc_id=r[1], source=r[2], section=r[3], position=r[4], text=r[5]), float(r[6]))
            for r in rows
        ]


class QdrantVectorStore:
    """Qdrant backend. Pass url=None to use the embedded in-process client."""

    def __init__(self, dim: int, url: str | None = None, collection: str = "rag_chunks") -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self.collection = collection
        self.client = QdrantClient(url=url) if url else QdrantClient(":memory:")
        if not self.client.collection_exists(collection):
            self.client.create_collection(collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
        self._next_id = 0

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        from qdrant_client.models import PointStruct

        points = []
        for c, v in zip(chunks, vectors):
            points.append(PointStruct(id=self._next_id, vector=np.asarray(v).tolist(), payload=c.__dict__))
            self._next_id += 1
        self.client.upsert(self.collection, points)

    def search(self, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        hits = self.client.query_points(self.collection, query=np.asarray(vector).tolist(), limit=k).points
        return [(Chunk(**h.payload), float(h.score)) for h in hits]
