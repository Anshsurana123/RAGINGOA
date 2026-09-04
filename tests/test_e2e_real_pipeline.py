"""
End-to-End Real Pipeline Tests:
Validates full multilingual queries across English, Hindi, and Marathi
through RAGPipelineOrchestrator.execute() verifying real latency, chunk provenance,
correct language routing, and stage timings telemetry.
"""

import asyncio
import pytest

import config
from pipeline.orchestrator import get_orchestrator
from pipeline.schemas import QueryRequest


@pytest.fixture(scope="module")
def orchestrator():
    return get_orchestrator()


class TestRealE2EPipeline:
    """Real end-to-end tests exercising all stages of the multilingual RAG pipeline."""

    def test_e2e_english_factual_query(self, orchestrator):
        """1. Real English query retrieves authentic chunks and returns grounded response."""
        req = QueryRequest(
            text="What are the popular beaches and coastal attractions in Goa?",
            language_hint="en",
            bypass_cache=True,
        )
        resp = asyncio.run(orchestrator.execute(req))

        assert resp is not None
        assert resp.language_detected == "en"
        assert resp.answer_source in ["extractive", "generated", "gold_answer_cache"]
        assert len(resp.answer) > 10
        assert len(resp.retrieved_chunks) > 0
        assert resp.retrieval_ms > 0
        assert resp.total_ms > 0

        # Validate stage timings audit trail
        stage_names = [st.stage for st in resp.stage_timings]
        assert "language_routing" in stage_names
        assert "query_embedding" in stage_names
        assert "vector_retrieval_and_merge" in stage_names
        assert "bm25_cross_encoder_reranking" in stage_names
        assert "generation" in stage_names

        for st in resp.stage_timings:
            assert st.ms >= 0.0

    def test_e2e_hindi_factual_query(self, orchestrator):
        """2. Real Hindi query routes to Hindi, searches Hindi index, and returns answer."""
        req = QueryRequest(
            text="गोवा के प्रमुख ऐतिहासिक किले कौन से हैं?",
            language_hint="hi",
            bypass_cache=True,
        )
        resp = asyncio.run(orchestrator.execute(req))

        assert resp is not None
        assert resp.language_detected == "hi"
        assert resp.answer_source in ["extractive", "generated", "gold_answer_cache"]
        assert len(resp.retrieved_chunks) > 0
        # Verify retrieved chunks contain Hindi content
        assert any(c.source_lang == "hi" for c in resp.retrieved_chunks)

    def test_e2e_marathi_factual_query(self, orchestrator):
        """3. Real Marathi query routes to Marathi, searches Marathi index, and returns answer."""
        req = QueryRequest(
            text="गोव्यातील प्रसिद्ध किल्ले कोणते आहेत?",
            language_hint="mr",
            bypass_cache=True,
        )
        resp = asyncio.run(orchestrator.execute(req))

        assert resp is not None
        assert resp.language_detected == "mr"
        assert resp.answer_source in ["extractive", "generated", "gold_answer_cache"]
        assert len(resp.retrieved_chunks) > 0
        assert any(c.source_lang == "mr" for c in resp.retrieved_chunks)

    def test_e2e_cross_lingual_federation(self, orchestrator):
        """4. Cross-lingual query searches across all language partitions when requested."""
        req = QueryRequest(
            text="Fort Aguada tourism and history",
            language_hint="en",
            cross_lingual=True,
            bypass_cache=True,
        )
        resp = asyncio.run(orchestrator.execute(req))

        assert resp is not None
        assert len(resp.retrieved_chunks) > 0
        assert resp.answer_source in ["extractive", "generated", "gold_answer_cache"]
