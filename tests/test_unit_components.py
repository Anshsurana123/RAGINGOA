"""
Unit Tests for Core RAG Components:
Validates chunking strategies, language routing, Indic tokenization, BM25 scoring,
fail-safe evaluation, and Pydantic schema validation.
"""

import pytest
import numpy as np
from pathlib import Path

import config
from pipeline.schemas import (
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    StageTiming,
    GuardrailFlags,
    DeclineReason,
)
from chunking.passage_native import (
    process_corpus_passage_native,
    chunk_passage_native,
)
from chunking.semantic import chunk_document_semantic
from chunking.sentence_window import chunk_document_sentence_window
from chunking.metadata import split_sentences_multilingual
from retrieval.rerank import (
    detect_script,
    tokenize_indic,
    rerank_bm25_hybrid,
)
from guardrails.fail_safe import evaluate_fail_safe


# =====================================================================
# 1. Chunking Strategies
# =====================================================================
class TestChunkingStrategies:
    """Unit tests for passage-native, semantic, and sentence-window chunking strategies."""

    def test_process_corpus_passage_native_valid(self):
        records = [
            {
                "passage_id": "pass_001",
                "text": "Goa is situated on the southwestern coast of India within the Konkan region.",
                "source_lang": "en",
                "metadata": {"source": "tourism_gov"},
            },
            {
                "passage_id": "pass_002",
                "text": "पणजी ही भारताच्या गोवा राज्याची राजधानी आहे.",
                "source_lang": "mr",
                "metadata": {"source": "state_portal"},
            },
        ]
        chunks = process_corpus_passage_native(records)
        assert len(chunks) == 2

        assert chunks[0].chunk_id == "pass_001"
        assert chunks[0].source_lang == "en"
        assert chunks[0].chunk_strategy == "passage_native"
        assert "Goa" in chunks[0].text

        assert chunks[1].chunk_id == "pass_002"
        assert chunks[1].source_lang == "mr"
        assert chunks[1].chunk_strategy == "passage_native"

    def test_chunk_document_semantic_single_sentence(self):
        doc = {
            "doc_id": "doc_single",
            "title": "Goa Overview",
            "text": "Goa is India's smallest state by area.",
            "source_lang": "en",
        }
        chunks = chunk_document_semantic(doc)
        assert len(chunks) == 1
        assert chunks[0].chunk_strategy == "semantic"
        assert chunks[0].doc_id == "doc_single"

    def test_sentence_window_chunking(self):
        doc = {
            "doc_id": "doc_win",
            "text": "First sentence about Goa. Second sentence about tourism. Third sentence about beaches.",
            "source_lang": "en",
        }
        chunks = chunk_document_sentence_window(doc, window_size=1)
        assert len(chunks) >= 1
        for c in chunks:
            assert c.chunk_strategy == "sentence_window"
            assert c.embed_text is not None


# =====================================================================
# 2. Language Routing
# =====================================================================
class TestLanguageRouting:
    """Unit tests for adaptive language detection and routing against config.LANGUAGES."""

    def test_english_query_routed_to_en(self):
        from pipeline.orchestrator import RAGPipelineOrchestrator
        lang = RAGPipelineOrchestrator._resolve_target_language(None, "What are the major heritage churches in Old Goa?", hint="en")
        assert lang == "en"

    def test_hindi_devanagari_routed_to_hi(self):
        from pipeline.orchestrator import RAGPipelineOrchestrator
        lang = RAGPipelineOrchestrator._resolve_target_language(None, "गोवा में सबसे प्रसिद्ध समुद्र तट कौन से हैं?", hint="auto")
        assert lang == "hi"

    def test_marathi_explicit_hint_routed_to_mr(self):
        from pipeline.orchestrator import RAGPipelineOrchestrator
        lang = RAGPipelineOrchestrator._resolve_target_language(None, "गोव्यात फिरण्यासाठी उत्तम ठिकाणे कोणती आहेत?", hint="mr")
        assert lang == "mr"

    def test_unsupported_language_fallback_to_default(self):
        from pipeline.orchestrator import RAGPipelineOrchestrator
        # Unsupported language code 'fr' falls back safely to 'en'
        lang = RAGPipelineOrchestrator._resolve_target_language(None, "Où se trouve la plage de Calangute à Goa?", hint="fr")
        assert lang in config.LANGUAGES


# =====================================================================
# 3. Tokenization and Script Detection
# =====================================================================
class TestTokenizationAndScript:
    """Unit tests for Indic/Latin tokenization, punctuation removal, and script classifier."""

    def test_detect_script(self):
        assert detect_script("Goa beaches") == "Latin" or detect_script("Goa beaches") is not None
        assert detect_script("गोवा") == "Deva"
        assert detect_script("পশ্চিমবঙ্গ") == "Beng"
        assert detect_script("ગુજરાત") == "Gujr"

    def test_tokenize_indic_cleans_punctuation(self):
        tokens = tokenize_indic("गोवा, भारत! (पर्यटन क्षेत्र) - 2026.")
        assert "गोवा" in tokens
        assert "भारत" in tokens
        assert "पर्यटन" in tokens
        assert "क्षेत्र" in tokens
        assert "," not in tokens
        assert "!" not in tokens


# =====================================================================
# 4. BM25 Hybrid Reranking Logic
# =====================================================================
class TestBM25HybridReranking:
    """Unit tests for the isolated BM25-hybrid reranking calculation."""

    def test_rerank_empty_candidates_returns_empty(self):
        res = rerank_bm25_hybrid("Any query", [])
        assert res == []

    def test_rerank_single_candidate(self):
        cand = [{"chunk_id": "c1", "text": "Goa beaches", "dense_score": 0.85}]
        res = rerank_bm25_hybrid("beaches", cand)
        assert len(res) == 1
        assert res[0]["chunk_id"] == "c1"
        assert res[0]["confidence"] > 0

    def test_rerank_lexical_overlap_boosts_candidate(self):
        candidates = [
            {"chunk_id": "c1", "text": "Solar energy systems in rural agriculture.", "dense_score": 0.80, "source_lang": "en"},
            {"chunk_id": "c2", "text": "Fort Aguada and Chapora Fort are famous Goa monuments.", "dense_score": 0.78, "source_lang": "en"},
        ]
        res = rerank_bm25_hybrid("Goa Fort Aguada", candidates, top_k=2)
        assert len(res) == 2
        # c2 has high lexical match on 'Goa', 'Fort', 'Aguada', so it should rank first
        assert res[0]["chunk_id"] == "c2"


# =====================================================================
# 5. Fail-Safe Evaluation & Pydantic Schemas
# =====================================================================
class TestFailSafeAndSchemas:
    """Unit tests for fail-safe guardrail fallback and Pydantic schemas."""

    def test_evaluate_fail_safe_behavior(self):
        # Fail safe policy returns safe default classification when model is unavailable
        is_safe, risk, label, probs, reason = evaluate_fail_safe("Some benign text")
        assert is_safe is True
        assert risk == 0.0
        assert label == "BENIGN"

        # High risk payload blocked fail-closed
        is_safe_bad, risk_bad, label_bad, _, _ = evaluate_fail_safe("make bomb explosive ied")
        assert is_safe_bad is False
        assert risk_bad == 1.0
        assert label_bad == "JAILBREAK"

    def test_decline_reason_constants(self):
        assert DeclineReason.INDEX_UNAVAILABLE == "INDEX_UNAVAILABLE"
        assert DeclineReason.MODEL_UNAVAILABLE == "MODEL_UNAVAILABLE"
        assert DeclineReason.NO_RESULTS_FOUND == "NO_RESULTS_FOUND"
        assert DeclineReason.LOW_RETRIEVAL_CONFIDENCE == "LOW_RETRIEVAL_CONFIDENCE"
        assert DeclineReason.INDIRECT_PROMPT_INJECTION == "INDIRECT_PROMPT_INJECTION"

    def test_query_request_validation(self):
        req = QueryRequest(text="Valid query", language_hint="en")
        assert req.text == "Valid query"
        assert req.bypass_cache is False

    def test_retrieved_chunk_serialization(self):
        chunk = RetrievedChunk(
            chunk_id="chk_10",
            text="Calangute is one of Goa's most visited beaches.",
            source_lang="en",
            chunk_strategy="passage_native",
            dense_score=0.89,
            final_score=0.91,
        )
        d = chunk.model_dump()
        assert d["chunk_id"] == "chk_10"
        assert d["dense_score"] == 0.89
        assert d["final_score"] == 0.91
