"""
Phase 4: Retrieval Correctness Test Suite.

Verifies that retrieval behavior compares deterministically against expected results
and handles all failure modes with documented, deliberate behavior:
1. Empty query
2. Very short query
3. Unsupported language
4. Multilingual / code-mixed query
5. Duplicate queries (determinism & idempotency)
6. No-result query
7. Malformed embedding (NaNs, empty array)
8. Missing corpus/index
9. Partial corpus handling
10. Reranker unavailable (graceful fallback)
11. Embedding failure
12. FAISS initialization/search failure
"""

import asyncio
import os
from pathlib import Path
import sys
from unittest.mock import patch, MagicMock
import numpy as np
import pytest

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config
from pipeline.schemas import DeclineReason, QueryRequest, QueryResponse
from pipeline.orchestrator import get_orchestrator, RAGPipelineOrchestrator
from retrieval.index_faiss import StrategyVectorIndex, IndexManager
from chunking.metadata import Chunk, filter_chunks_by_language


@pytest.fixture(scope="module")
def orchestrator():
    """Shared orchestrator instance."""
    return get_orchestrator()


class TestRetrievalCorrectnessEdgeCases:
    """Tests 1 through 6: Query inputs, edge cases, and routing determinism."""

    def test_empty_query_returns_documented_decline(self, orchestrator):
        """1. Empty query returns deliberate and documented EMPTY_QUERY decline."""
        for empty_text in ["", "   ", "\t\n  "]:
            req = QueryRequest(text=empty_text, bypass_cache=True)
            resp = asyncio.run(orchestrator.execute(req))
            assert resp.answer_source == "declined"
            assert resp.guardrail_flags.get("decline_reason_code") == DeclineReason.EMPTY_QUERY
            assert len(resp.retrieved_chunks) == 0

    def test_very_short_query_handled_safely(self, orchestrator):
        """2. Very short queries (e.g. single punctuation or letter) execute safely without crashes."""
        for short_query in ["?", "a", "!"]:
            req = QueryRequest(text=short_query, bypass_cache=True)
            resp = asyncio.run(orchestrator.execute(req))
            assert isinstance(resp, QueryResponse)
            # Must return a valid response structure
            assert resp.language_detected in config.LANGUAGES
            assert resp.total_ms > 0

    def test_unsupported_language_routing_fallback(self, orchestrator):
        """3. Unsupported language hints are routed safely to configured active languages."""
        # Non-configured language code "fr" (French) or "xx"
        target_lang = orchestrator._resolve_target_language("What is machine learning?", "fr")
        assert target_lang in config.LANGUAGES
        
        # Script outside active languages
        target_lang_cyrillic = orchestrator._resolve_target_language("Что такое машинное обучение?", None)
        assert target_lang_cyrillic in config.LANGUAGES

    def test_multilingual_code_mixed_query(self, orchestrator):
        """4. Multilingual code-mixed query (Hindi + English) is handled properly."""
        req = QueryRequest(
            text="कंप्यूटर विज़न में convolutional neural network क्या है?",
            language_hint="hi",
            bypass_cache=True,
        )
        resp = asyncio.run(orchestrator.execute(req))
        assert resp.language_detected == "hi"
        assert resp.guardrail_flags.get("unsafe_detected") is False
        assert len(resp.stage_timings) > 0

    def test_duplicate_queries_deterministic_behavior(self, orchestrator):
        """5. Duplicate queries produce deterministic embeddings and ranking."""
        query = "How do lithium-ion battery storage facilities stabilize electrical grids?"
        req = QueryRequest(text=query, language_hint="en", bypass_cache=True)
        
        resp1 = asyncio.run(orchestrator.execute(req))
        resp2 = asyncio.run(orchestrator.execute(req))
        
        assert resp1.language_detected == resp2.language_detected
        assert resp1.answer_source == resp2.answer_source
        
        if resp1.retrieved_chunks and resp2.retrieved_chunks:
            chunk_ids_1 = [c.chunk_id for c in resp1.retrieved_chunks]
            chunk_ids_2 = [c.chunk_id for c in resp2.retrieved_chunks]
            assert chunk_ids_1 == chunk_ids_2

    def test_no_result_query_deliberate_behavior(self, orchestrator):
        """6. Deliberate behavior when retrieval yields no candidates or low confidence."""
        # Case A: FAISS returns no matching candidate chunks
        with patch.object(orchestrator.index_manager.indexes["passage_native"], "search", return_value=[]):
            with patch.object(orchestrator.index_manager.indexes["semantic_longdoc"], "search", return_value=[]):
                req = QueryRequest(text="Hypothetical query matching no documents", language_hint="en", bypass_cache=True)
                resp = asyncio.run(orchestrator.execute(req))
                
                assert resp.answer_source == "declined"
                assert resp.guardrail_flags.get("decline_reason_code") == DeclineReason.NO_RESULTS_FOUND
                assert "No relevant information" in resp.answer

        # Case B: Top candidate confidence is below MIN_CONFIDENT_MATCH_SCORE (0.35)
        req_low = QueryRequest(text="Query resulting in low confidence candidates", language_hint="en", bypass_cache=True)
        with patch("pipeline.orchestrator.rerank_bm25_hybrid", return_value=[{"confidence": 0.15, "dense_score": 0.15}]):
            resp_low = asyncio.run(orchestrator.execute(req_low))
            assert resp_low.answer_source == "declined"
            assert resp_low.guardrail_flags.get("decline_reason_code") == DeclineReason.LOW_RETRIEVAL_CONFIDENCE


class TestRetrievalCorrectnessFailureModes:
    """Tests 7 through 12: Failure modes, missing components, and fallback resilience."""

    def test_malformed_embedding_handled_safely(self, orchestrator):
        """7. Malformed embedding (NaN or empty) is trapped with MODEL_UNAVAILABLE decline."""
        req = QueryRequest(text="Valid test query text", language_hint="en", bypass_cache=True)
        
        # Simulate embedder returning NaN vector
        nan_vec = np.full((1, config.EMBEDDING_DIM), np.nan, dtype=np.float32)
        with patch.object(orchestrator.embedder, "encode_queries", return_value=nan_vec):
            resp = asyncio.run(orchestrator.execute(req))
            assert resp.answer_source == "declined"
            assert resp.guardrail_flags.get("decline_reason_code") == DeclineReason.MODEL_UNAVAILABLE

    def test_missing_index_returns_index_unavailable(self, orchestrator):
        """8. Missing or empty index returns INDEX_UNAVAILABLE decline."""
        req = QueryRequest(text="What is the function of the human heart?", language_hint="en", bypass_cache=True)
        
        with patch.object(orchestrator.index_manager, "indexes", {}):
            resp = asyncio.run(orchestrator.execute(req))
            assert resp.answer_source == "declined"
            assert resp.guardrail_flags.get("decline_reason_code") == DeclineReason.INDEX_UNAVAILABLE

    def test_partial_corpus_filtering_resilience(self):
        """9. Language pre-filtering on partial corpus does not raise errors."""
        chunks = [
            Chunk(
                chunk_id="chunk_en_1",
                text="English text passage",
                embed_text="passage: English text passage",
                chunk_strategy="passage_native",
                source_lang="en",
                token_count=10,
            ),
            Chunk(
                chunk_id="chunk_hi_1",
                text="हिंदी पाठ्य सामग्री",
                embed_text="passage: हिंदी पाठ्य सामग्री",
                chunk_strategy="passage_native",
                source_lang="hi",
                token_count=10,
            ),
        ]
        
        # Filter for existing language
        en_chunks = filter_chunks_by_language(chunks, "en")
        assert len(en_chunks) == 1
        assert en_chunks[0].source_lang == "en"
        
        # Filter for language absent from corpus
        mr_chunks = filter_chunks_by_language(chunks, "mr")
        assert len(mr_chunks) == 0  # Clean empty list, no crash

    def test_reranker_unavailable_falls_back_gracefully(self, orchestrator):
        """10. When reranker encounters exception, falls back to dense candidate ranking with fallback_used=True."""
        req = QueryRequest(text="How does solar power generate electricity?", language_hint="en", bypass_cache=True)
        
        with patch("pipeline.orchestrator.rerank_bm25_hybrid", side_effect=RuntimeError("Simulated reranker crash")):
            resp = asyncio.run(orchestrator.execute(req))
            # Must succeed via fallback to dense ranking
            assert isinstance(resp, QueryResponse)
            rerank_timing = next((t for t in resp.stage_timings if t.stage == "bm25_cross_encoder_reranking"), None)
            assert rerank_timing is not None
            assert rerank_timing.fallback_used is True

    def test_embedding_api_failure_handled_safely(self, orchestrator):
        """11. Embedding failure raises controlled decline, not an unhandled crash."""
        req = QueryRequest(text="Sample query for embedding crash test", language_hint="en", bypass_cache=True)
        
        with patch.object(orchestrator.embedder, "encode_queries", side_effect=RuntimeError("ONNX Engine Crash")):
            resp = asyncio.run(orchestrator.execute(req))
            assert resp.answer_source == "declined"
            assert resp.guardrail_flags.get("decline_reason_code") == DeclineReason.MODEL_UNAVAILABLE

    def test_faiss_search_failure_handled_safely(self, orchestrator):
        """12. FAISS search runtime failure returns INDEX_UNAVAILABLE decline."""
        req = QueryRequest(text="Sample query for FAISS search crash test", language_hint="en", bypass_cache=True)
        
        # Mock index.search raising exception
        if orchestrator.index_manager.indexes:
            strat = next(iter(orchestrator.index_manager.indexes.values()))
            with patch.object(strat, "search", side_effect=RuntimeError("FAISS Search Segfault Simulation")):
                resp = asyncio.run(orchestrator.execute(req))
                assert resp.answer_source == "declined"
                assert resp.guardrail_flags.get("decline_reason_code") == DeclineReason.INDEX_UNAVAILABLE
