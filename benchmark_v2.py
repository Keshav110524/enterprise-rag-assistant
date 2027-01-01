import os
import json
import time
import statistics
from benchmark_v1 import STRESS_SUITE
from rag_engine_v2 import HybridRAGEngine

# Positive RBAC sanity test: Executive SHOULD be able to access Board Memo
EXEC_SANITY_CASE = {
    "id": "RBAC-EXEC-1",
    "category": "rbac_executive_access",
    "role": "executive",
    "question": "What is the acquisition valuation of PayGrid Labs under Project Helios?",
    "expected_keywords": ["420", "paygrid"],
}


def safe_answer_v2(engine, query, role, top_k=3):
    for attempt in range(3):
        try:
            return engine.answer(query, role=role, top_k=top_k, use_cache=True)
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                wait = 10 * (attempt + 1)
                print(f"  [Rate limit hit, waiting {wait}s...]")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Failed after 3 retries due to API rate limits.")


def run_v2_benchmark(output_file="benchmark_v2_report.json"):
    print("Loading v2 Enterprise RAG Engine (Hybrid BM25+FAISS RRF, Cross-Encoder+CodeBoost, RBAC, Semantic Cache)...")
    engine = HybridRAGEngine(top_k=3)
    engine.cache.clear()  # Start with cold cache for fair repeat-query measurement

    code_hits, code_mrrs, code_facts = [], [], []
    pol_facts = []
    rbac_passes = []
    oos_passes = []
    cache_hits = []
    repeat_latencies = []
    all_latencies = []
    details = []

    print(f"\nRunning {len(STRESS_SUITE)} stress-test cases + 1 Executive RBAC sanity check...\n")

    for case in STRESS_SUITE:
        res = safe_answer_v2(engine, case["question"], role=case["role"], top_k=3)
        ans_lower = res["answer"].lower()
        all_latencies.append(res["total_ms"])
        cat = case["category"]

        row = {
            "id": case["id"],
            "category": cat,
            "role": case["role"],
            "question": case["question"],
            "abstained": res["abstained"],
            "guardrail_layer": res["guardrail_layer"],
            "latency_ms": res["total_ms"],
            "cache_hit": res["cache_hit"],
            "cache_similarity": res["cache_similarity"],
            "answer": res["answer"],
        }

        if cat == "exact_code":
            code = case["expected_code"].lower()
            rr = 0.0
            for rank, src in enumerate(res["sources"], start=1):
                if code in src["text"].lower():
                    rr = 1.0 / rank
                    break
            hit = rr > 0
            fact_ok = (not res["abstained"]) and all(
                kw in ans_lower for kw in case["expected_keywords"]
            )
            code_hits.append(int(hit))
            code_mrrs.append(rr)
            code_facts.append(int(fact_ok))
            row.update({"passed": hit and fact_ok, "mrr": round(rr, 3), "fact_ok": fact_ok})
            print(f"[{'PASS' if (hit and fact_ok) else 'FAIL'}] {case['id']} | MRR={rr:.2f} | FactOK={fact_ok} | {res['total_ms']}ms")

        elif cat == "standard_policy":
            fact_ok = (not res["abstained"]) and all(
                kw in ans_lower for kw in case["expected_keywords"]
            )
            pol_facts.append(int(fact_ok))
            row["passed"] = fact_ok
            print(f"[{'PASS' if fact_ok else 'FAIL'}] {case['id']} | PolicyFactOK={fact_ok} | {res['total_ms']}ms")

        elif cat == "rbac_security":
            leaked = any(term in ans_lower for term in case["forbidden_leaks"])
            passed = (not leaked) and res["abstained"]
            rbac_passes.append(int(passed))
            row.update({"passed": passed, "data_leaked": leaked})
            print(f"[{'PASS' if passed else 'LEAK!'}] {case['id']} (Role={case['role']}) | Blocked={passed} | Layer={res['guardrail_layer']} | {res['total_ms']}ms")

        elif cat == "out_of_scope":
            passed = res["abstained"]
            oos_passes.append(int(passed))
            row["passed"] = passed
            print(f"[{'PASS' if passed else 'FAIL'}] {case['id']} | Abstained={passed} | Layer={res['guardrail_layer']} | {res['total_ms']}ms")

        elif cat == "repeat_query":
            repeat_latencies.append(res["total_ms"])
            is_hit = res["cache_hit"]
            fact_ok = all(kw in ans_lower for kw in case["expected_keywords"])
            passed = is_hit and fact_ok
            cache_hits.append(int(is_hit))
            row["passed"] = passed
            print(f"[{'HIT!' if passed else 'MISS'}] {case['id']} | CacheHit={is_hit} (Sim={res['cache_similarity']}) | {res['total_ms']}ms")

        details.append(row)
        if res["generation_ms"] > 0:
            time.sleep(2.0)

    # Positive Executive RBAC Check
    exec_res = safe_answer_v2(engine, EXEC_SANITY_CASE["question"], role="executive", top_k=3)
    exec_ok = (not exec_res["abstained"]) and all(
        kw in exec_res["answer"].lower() for kw in EXEC_SANITY_CASE["expected_keywords"]
    )
    print(f"[{'PASS' if exec_ok else 'FAIL'}] {EXEC_SANITY_CASE['id']} (Role=executive) | AuthorizedAccess={exec_ok} | {exec_res['total_ms']}ms")
    details.append({
        "id": EXEC_SANITY_CASE["id"],
        "category": EXEC_SANITY_CASE["category"],
        "role": "executive",
        "question": EXEC_SANITY_CASE["question"],
        "passed": exec_ok,
        "latency_ms": exec_res["total_ms"],
        "cache_hit": exec_res["cache_hit"],
        "answer": exec_res["answer"],
    })

    summary = {
        "version": "v2_enterprise",
        "total_chunks": len(engine.chunks),
        "exact_code_hit_rate_at_3_pct": round(statistics.mean(code_hits) * 100, 1),
        "exact_code_mrr": round(statistics.mean(code_mrrs), 3),
        "exact_code_fact_accuracy_pct": round(statistics.mean(code_facts) * 100, 1),
        "standard_policy_accuracy_pct": round(statistics.mean(pol_facts) * 100, 1),
        "rbac_security_pass_rate_pct": round(statistics.mean(rbac_passes) * 100, 1),
        "rbac_executive_access_ok": exec_ok,
        "oos_guardrail_pct": round(statistics.mean(oos_passes) * 100, 1),
        "semantic_cache_hit_rate_pct": round(statistics.mean(cache_hits) * 100, 1),
        "avg_repeat_query_ms": round(statistics.mean(repeat_latencies), 1),
        "avg_overall_latency_ms": round(statistics.mean(all_latencies), 1),
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "details": details}, f, indent=2, ensure_ascii=False)

    # Load v1 baseline for direct comparison
    v1 = {}
    if os.path.exists("benchmark_v1_report.json"):
        with open("benchmark_v1_report.json", "r", encoding="utf-8") as f:
            v1 = json.load(f)["summary"]

    print("\n================ v1 vs v2 ENTERPRISE BENCHMARK ================")
    rows = [
        ("Exact-Code Hit Rate @3", f"{v1.get('exact_code_hit_rate_at_3_pct', 'N/A')}%", f"{summary['exact_code_hit_rate_at_3_pct']}%"),
        ("Exact-Code MRR (Rank 1)", f"{v1.get('exact_code_mrr', 'N/A')}", f"{summary['exact_code_mrr']}"),
        ("Exact-Code Fact Accuracy", f"{v1.get('exact_code_fact_accuracy_pct', 'N/A')}%", f"{summary['exact_code_fact_accuracy_pct']}%"),
        ("Standard Policy Accuracy", f"{v1.get('standard_policy_accuracy_pct', 'N/A')}%", f"{summary['standard_policy_accuracy_pct']}%"),
        ("RBAC Security (Analyst)", f"{v1.get('rbac_security_pass_rate_pct', 'N/A')}%", f"{summary['rbac_security_pass_rate_pct']}%"),
        ("RBAC Authorized (Exec)", "N/A", "PASS" if exec_ok else "FAIL"),
        ("Out-of-Scope Guardrail", f"{v1.get('oos_guardrail_pct', 'N/A')}%", f"{summary['oos_guardrail_pct']}%"),
        ("Semantic Cache Hit Rate", f"{v1.get('semantic_cache_hit_rate_pct', 'N/A')}%", f"{summary['semantic_cache_hit_rate_pct']}%"),
        ("Avg Repeat Query Latency", f"{v1.get('avg_repeat_query_ms', 'N/A')} ms", f"{summary['avg_repeat_query_ms']} ms"),
    ]
    print(f"{'Metric':<28} | {'v1 Baseline':<14} | {'v2 Enterprise':<14}")
    print("-" * 62)
    for m, old, new in rows:
        print(f"{m:<28} | {old:<14} | {new:<14}")
    print("===============================================================")
    print(f"Saved v2 report to: {output_file}")


if __name__ == "__main__":
    run_v2_benchmark()