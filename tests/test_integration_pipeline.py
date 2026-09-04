"""
Integration Pipeline Tests:
Validates real components interacting end-to-end without mocking:
ONNX Embedder -> FAISS HNSW Multi-Strategy Retrieval -> BM25-Hybrid Reranking
-> Prompt-Guard Context Scanning -> Grounded Generation.
"""

import pytest
import numpy as np

import config
from retrieval.embed import get_embedder
from retrieval.index_faiss import get_index_manager
from retrieval.rerank import rerank_bm25_hybrid
from guardrails.prompt_guard import get_prompt_guard_detector
from generation.extractive import generate_extractive_answer
from guardrails.post_generation import check_grounding


@pytest.fixture(scope="module")
def embedder():
    return get_embedder()


@pytest.fixture(scope="module")
def index_manager():
    return get_index_manager()


@pytest.fixture(scope="module")
def prompt_guard():
    return get_prompt_guard_detector()


class TestRealPipelineIntegration:
    """Integration test suite executing real ONNX and FAISS components."""

    def test_real_embedding_to_faiss_retrieval(self, embedder, index_manager):
        """1. Real ONNX embedding vector feeds directly into FAISS HNSW retrieval."""
        query = "What is the capital of Goa and what are its major landmarks?"
        
        # 1. Real ONNX vectorization
        q_vec = embedder.encode_queries(query)
        assert q_vec is not None
        assert q_vec.shape == (1, config.EMBEDDING_DIM)
        # Unit norm check
        norm = np.linalg.norm(q_vec[0])
        assert abs(norm - 1.0) < 1e-3

        # 2. Real FAISS search
        assert "passage_native" in index_manager.indexes
        candidates = index_manager.indexes["passage_native"].search(
            query_vec=q_vec,
            target_lang="en",
            top_k=10,
        )
        assert len(candidates) > 0
        for cand in candidates:
            assert cand["chunk_id"]
            assert cand["text"]
            assert cand["source_lang"] == "en"
            assert cand["score"] > 0

    def test_real_retrieval_to_bm25_rerank(self, embedder, index_manager):
        """2. Retrieved real candidates are re-ranked using real BM25-hybrid scorer."""
        query = "Fort Aguada lighthouse history"
        q_vec = embedder.encode_queries(query)
        raw_candidates = index_manager.indexes["passage_native"].search(
            query_vec=q_vec,
            target_lang="en",
            top_k=15,
        )
        assert len(raw_candidates) > 0

        reranked = rerank_bm25_hybrid(
            query_text=query,
            candidates=raw_candidates,
            bm25_weight=config.HYBRID_BM25_WEIGHT,
            top_k=5,
        )
        assert len(reranked) <= 5
        # Verify scores are sorted monotonically descending
        scores = [c["final_score"] for c in reranked]
        assert scores == sorted(scores, reverse=True)
        assert all("confidence" in c for c in reranked)

    def test_real_rerank_to_context_scan_and_extractive_generation(self, embedder, index_manager, prompt_guard):
        """3. Re-ranked real candidates scanned for IPI, then fed to extractive synthesis and grounded."""
        query = "Where is the Basilica of Bom Jesus located in Goa?"
        q_vec = embedder.encode_queries(query)
        raw_candidates = index_manager.indexes["passage_native"].search(
            query_vec=q_vec,
            target_lang="en",
            top_k=10,
        )
        reranked = rerank_bm25_hybrid(query, raw_candidates, top_k=5)

        # Context scan
        clean_chunks, dropped_chunks = prompt_guard.scan_context_chunks(reranked)
        assert len(clean_chunks) > 0

        # Generation
        ans_dict = generate_extractive_answer(
            query=query,
            retrieved_chunks=clean_chunks,
            query_vector=q_vec,
            target_lang="en",
            bypass_cache=True,
        )
        assert ans_dict["answer"]
        assert ans_dict["answer_source"] in ["extractive", "gold_answer_cache"]

        # Post-generation grounding check
        is_grounded, g_score, final_ans, g_reason = check_grounding(
            answer=ans_dict["answer"],
            retrieved_chunks=clean_chunks,
        )
        assert is_grounded is True
        assert g_score >= 0.30
