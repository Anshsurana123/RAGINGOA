"""
Pipeline Performance Profiler:
Uses cProfile and pstats to profile the full retrieval and generation path across
multilingual queries, identifying bottlenecks, redundant tokenization passes,
or vector normalizations.
"""

import asyncio
import cProfile
import pstats
import sys
from io import StringIO
from pathlib import Path

# Configure UTF-8 output for Windows console
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from pipeline.orchestrator import get_orchestrator
from pipeline.schemas import QueryRequest


def run_profile_suite(num_queries: int = 10):
    output_dir = config.BASE_DIR / "benchmark" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_file = output_dir / "pipeline_profile_report.txt"

    print("Initializing pipeline orchestrator for profiling...")
    orchestrator = get_orchestrator()

    test_queries = [
        ("What are the best beaches and historical forts to visit in Goa?", "en"),
        ("गोवा में घूमने के लिए सबसे प्रसिद्ध समुद्र तट और ऐतिहासिक स्थल कौन से हैं?", "hi"),
        ("गोव्यात पाहण्यासारखे प्रसिद्ध किल्ले आणि किनारे कोणते आहेत?", "mr"),
        ("Tell me about the architecture of Basilica of Bom Jesus.", "en"),
        ("पणजी शहरातील प्रमुख प्रेक्षणीय स्थळे कोणती आहेत?", "mr"),
    ]

    print(f"Executing {num_queries} queries under cProfile instrumentation...")
    profiler = cProfile.Profile()
    profiler.enable()

    for i in range(num_queries):
        query_text, lang = test_queries[i % len(test_queries)]
        req = QueryRequest(text=query_text, language_hint=lang, bypass_cache=True)
        resp = asyncio.run(orchestrator.execute(req))
        assert resp is not None

    profiler.disable()
    print("Profiling complete. Generating performance statistics...")

    s = StringIO()
    ps = pstats.Stats(profiler, stream=s)
    ps.strip_dirs()

    # Write report
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("RAG PIPELINE PERFORMANCE PROFILING REPORT (cProfile)\n")
        f.write(f"Total Instrumented Queries: {num_queries} (English, Hindi, Marathi)\n")
        f.write("=" * 80 + "\n\n")

        # Top 30 cumulative time
        f.write("--- TOP 30 FUNCTIONS BY CUMULATIVE TIME ---\n")
        s.truncate(0)
        s.seek(0)
        ps.sort_stats("cumulative").print_stats(30)
        f.write(s.getvalue())
        f.write("\n\n")

        # Top 30 self time
        f.write("--- TOP 30 FUNCTIONS BY SELF TIME (PER-FUNCTION OVERHEAD) ---\n")
        s.truncate(0)
        s.seek(0)
        ps.sort_stats("time").print_stats(30)
        f.write(s.getvalue())
        f.write("\n\n")

        # Top 30 call count
        f.write("--- TOP 30 FUNCTIONS BY CALL COUNT ---\n")
        s.truncate(0)
        s.seek(0)
        ps.sort_stats("calls").print_stats(30)
        f.write(s.getvalue())

    print(f"Profile report successfully written to: {report_file}")


if __name__ == "__main__":
    run_profile_suite(num_queries=10)
