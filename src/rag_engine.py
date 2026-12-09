"""Hybrid BM25 + TF-IDF Cosine + Reciprocal Rank Fusion RAG Engine over Aerospace SOP Manuals."""

from collections import Counter
import json
import math
from pathlib import Path
import re
from typing import Any


def tokenize(text: str) -> list[str]:
    """Tokenize aerospace manuals while preserving codes like FL340, Hp30, LPV-200, G5."""
    return re.findall(r"[a-z0-9][a-z0-9\-/\.]{0,24}", text.lower())


class HybridManualRAG:
    """Zero-dependency offline hybrid retriever (BM25 + TF-IDF Cosine via RRF)."""

    def __init__(self, corpus_path: str | Path | None = None) -> None:
        if corpus_path is None:
            corpus_path = Path(__file__).resolve().parents[1] / "data" / "manuals" / "sop_corpus.json"
        with open(corpus_path, "r", encoding="utf-8") as f:
            self.docs: list[dict[str, Any]] = json.load(f)

        self.doc_tokens: list[list[str]] = []
        self.doc_tf: list[Counter[str]] = []
        self.df: Counter[str] = Counter()

        for doc in self.docs:
            combined = " ".join(
                [
                    doc.get("doc_id", ""),
                    doc.get("title", ""),
                    " ".join(doc.get("hazard_tags", [])),
                    " ".join(doc.get("keywords", [])),
                    doc.get("text", ""),
                ]
            )
            toks = tokenize(combined)
            self.doc_tokens.append(toks)
            tf = Counter(toks)
            self.doc_tf.append(tf)
            for term in tf.keys():
                self.df[term] += 1

        self.n_docs = max(1, len(self.docs))
        self.avg_dl = sum(len(t) for t in self.doc_tokens) / self.n_docs
        self.idf: dict[str, float] = {
            term: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in self.df.items()
        }
        self.doc_tfidf_norms: list[float] = []
        for tf in self.doc_tf:
            norm_sq = sum(((1.0 + math.log(cnt)) * self.idf.get(t, 0.0)) ** 2 for t, cnt in tf.items())
            self.doc_tfidf_norms.append(math.sqrt(norm_sq) or 1.0)

    def _bm25_scores(self, q_tokens: list[str], candidate_indices: list[int]) -> dict[int, float]:
        k1 = 1.5
        b = 0.75
        scores: dict[int, float] = {}
        for idx in candidate_indices:
            dl = len(self.doc_tokens[idx]) or 1
            tf = self.doc_tf[idx]
            score = 0.0
            for qt in q_tokens:
                freq = tf.get(qt, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(qt, 0.0)
                denom = freq + k1 * (1.0 - b + b * dl / self.avg_dl)
                score += idf * (freq * (k1 + 1.0)) / denom
            scores[idx] = score
        return scores

    def _cosine_scores(self, q_tokens: list[str], candidate_indices: list[int]) -> dict[int, float]:
        q_tf = Counter(q_tokens)
        q_weights: dict[str, float] = {
            t: (1.0 + math.log(cnt)) * self.idf.get(t, 0.0) for t, cnt in q_tf.items()
        }
        q_norm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0
        scores: dict[int, float] = {}
        for idx in candidate_indices:
            tf = self.doc_tf[idx]
            dot = 0.0
            for t, qw in q_weights.items():
                if t in tf:
                    dw = (1.0 + math.log(tf[t])) * self.idf.get(t, 0.0)
                    dot += qw * dw
            scores[idx] = dot / (q_norm * self.doc_tfidf_norms[idx])
        return scores

    def retrieve(self, query: str, domain: str = "both", top_k: int = 6) -> list[dict[str, Any]]:
        """Retrieve top_k SOP clauses using BM25 + TF-IDF Cosine Reciprocal Rank Fusion."""
        q_tokens = tokenize(query)
        if domain == "both":
            candidates = list(range(len(self.docs)))
        elif domain == "aviation":
            candidates = [i for i, d in enumerate(self.docs) if d.get("domain") == "aviation"]
        elif domain == "satellite":
            candidates = [i for i, d in enumerate(self.docs) if d.get("domain") == "satellite"]
        else:
            candidates = [i for i, d in enumerate(self.docs) if d.get("domain") in {domain, "general"}]

        if not candidates:
            return []

        bm25 = self._bm25_scores(q_tokens, candidates)
        cos = self._cosine_scores(q_tokens, candidates)

        bm25_rank = {idx: r + 1 for r, idx in enumerate(sorted(candidates, key=lambda i: bm25[i], reverse=True))}
        cos_rank = {idx: r + 1 for r, idx in enumerate(sorted(candidates, key=lambda i: cos[i], reverse=True))}

        rrf_k = 60.0
        fused: list[tuple[float, int]] = []
        for idx in candidates:
            rrf_score = 1.0 / (rrf_k + bm25_rank[idx]) + 1.0 / (rrf_k + cos_rank[idx])
            fused.append((rrf_score, idx))

        fused.sort(key=lambda x: x[0], reverse=True)
        results: list[dict[str, Any]] = []
        for score, idx in fused[:top_k]:
            item = dict(self.docs[idx])
            item["rrf_score"] = round(score, 5)
            results.append(item)
        return results
