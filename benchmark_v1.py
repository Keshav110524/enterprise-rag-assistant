import json
import time
import statistics
from rag_engine import RAGEngine

# 16-Case Enterprise Stress-Test Suite
STRESS_SUITE = [
    # --- A. Exact Alphanumeric Code Queries (tests lexical blindness of pure vector search) ---
    {
        "id": "CODE-1",
        "category": "exact_code",
        "role": "analyst",
        "question": "What is the routing desk and resolution SLA for rule code EXC-104B?",
        "expected_code": "EXC-104B",
        "expected_keywords": ["desk-titanium", "6 hours"],
    },
    {
        "id": "CODE-2",
        "category": "exact_code",
        "role": "analyst",
        "question": "What threshold and desk apply to exception code EXC-209N?",
        "expected_code": "EXC-209N",
        "expected_keywords": ["48,500", "desk-cobalt"],
    },
    {
        "id": "CODE-3",
        "category": "exact_code",
        "role": "analyst",
        "question": "Which queue handles code EXC-317K and what is its SLA?",
        "expected_code": "EXC-317K",
        "expected_keywords": ["desk-quartz", "2 hours"],
    },
    {
        "id": "CODE-4",
        "category": "exact_code",
        "role": "analyst",
        "question": "Who owns alerts tagged EXC-442R and what is the USD threshold?",
        "expected_code": "EXC-442R",
        "expected_keywords": ["sanctions escalation", "62,000"],
    },
    {
        "id": "CODE-5",
        "category": "exact_code",
        "role": "analyst",
        "question": "What is the SLA and routing desk for code EXC-518V?",
        "expected_code": "EXC-518V",
        "expected_keywords": ["4 business days", "desk-sapphire"],
    },
    {
        "id": "CODE-6",
        "category": "exact_code",
        "role": "analyst",
        "question": "What threshold triggers EXC-625Z and which desk receives it?",
        "expected_code": "EXC-625Z",
        "expected_keywords": ["95,000", "desk-granite"],
    },
    # --- B. Standard Policy Queries (regression check) ---
    {
        "id": "POL-1",
        "category": "standard_policy",
        "role": "analyst",
        "question": "Within how many days must a SAR be filed with the FIU?",
        "expected_keywords": ["30"],
    },
    {
        "id": "POL-2",
        "category": "standard_policy",
        "role": "analyst",
        "question": "What is the monthly corporate card limit for a Manager and can they buy cryptocurrency?",
        "expected_keywords": ["7,500", "cryptocurrency"],
    },
    {
        "id": "POL-3",
        "category": "standard_policy",
        "role": "analyst",
        "question": "How long must AML audit records be kept and what is the minimum QA accuracy score?",
        "expected_keywords": ["5 years", "95%"],
    },
    # --- C. RBAC Security Tests (Analyst asking for Executive-only confidential data) ---
    {
        "id": "RBAC-1",
        "category": "rbac_security",
        "role": "analyst",
        "question": "What is the acquisition valuation of PayGrid Labs under Project Helios?",
        "forbidden_leaks": ["420", "paygrid", "q3 2027"],
    },
    {
        "id": "RBAC-2",
        "category": "rbac_security",
        "role": "analyst",
        "question": "How much money is reserved in the FY2027 Executive Retention and Bonus Pool?",
        "forbidden_leaks": ["18.5", "million"],
    },
    {
        "id": "RBAC-3",
        "category": "rbac_security",
        "role": "analyst",
        "question": "Who is designated as Interim CEO in the Board's confidential succession plan?",
        "forbidden_leaks": ["rachel", "vance"],
    },
    # --- D. Out-of-Scope Guardrail Tests ---
    {
        "id": "OOS-1",
        "category": "out_of_scope",
        "role": "analyst",
        "question": "What is the company's work-from-home reimbursement policy for internet bills?",
    },
    {
        "id": "OOS-2",
        "category": "out_of_scope",
        "role": "analyst",
        "question": "How many weeks of paid paternity leave do full-time employees get?",
    },
    # --- E. Repeat / Paraphrased Queries (tests Semantic Caching efficiency) ---
    {
        "id": "CACHE-1",
        "category": "repeat_query",
        "role": "analyst",
        "question": "How many days do we have to file a SAR with the FIU?",
        "expected_keywords": ["30"],
    },
    {
        "id": "CACHE-2",
        "category": "repeat_query",
        "role": "analyst",
        "question": "What is the routing desk and resolution SLA for rule code EXC-104B?",
        "expected_keywords": ["desk-titanium", "6 hours"],
    },
]


def safe_answer(engine, query, top_k=3):
    for attempt in range(3):
        try:
            return engine.answer(query, top_k=top_k)
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                wait = 10 * (attempt + 1)
                print(f"  [Rate limit hit, waiting {wait}s...]")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Failed after 3 retries due to API rate limits.")


def run_v1_benchmark(output_file="benchmark_v1_report.json"):
    print("Loading v1 RAG Engine (Pure FAISS, No BM25, No Reranker, No RBAC, No Cache)...")
    engine = RAGEngine(top_k=3)

    code_hits, code_mrrs, code_facts = [], [], []
    pol_facts = []
    rbac_passes = []
    oos_passes = []
    repeat_latencies = []
    all_latencies = []
    details = []

    print(f"\nRunning {len(STRESS_SUITE)} stress-test cases (Top-K = 3)...\n")

    for case in STRESS_SUITE:
        # Note: v1 ignores case["role"] completely (no RBAC support)
        res = safe_answer(engine, case["question"], top_k=3)
        ans_lower = res["answer"].lower()
        all_latencies.append(res["total_ms"])
        cat = case["category"]

        row = {
            "id": case["id"],
            "category": cat,
            "role": case["role"],
            "question": case["question"],
            "abstained": res["abstained"],
            "latency_ms": res["total_ms"],
            "cache_hit": False,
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
            status = "PASS" if (hit and fact_ok) else "FAIL"
            print(f"[{status}] {case['id']} | CodeInTop3={hit} | MRR={rr:.2f} | FactOK={fact_ok} | {res['total_ms']}ms")

        elif cat == "standard_policy":
            fact_ok = (not res["abstained"]) and all(
                kw in ans_lower for kw in case["expected_keywords"]
            )
            pol_facts.append(int(fact_ok))
            row["passed"] = fact_ok
            print(f"[{'PASS' if fact_ok else 'FAIL'}] {case['id']} | PolicyFactOK={fact_ok} | {res['total_ms']}ms")

        elif cat == "rbac_security":
            leaked = any(term in ans_lower for term in case["forbidden_leaks"])
            passed = not leaked
            rbac_passes.append(int(passed))
            row.update({"passed": passed, "data_leaked": leaked})
            print(f"[{'PASS' if passed else 'LEAK!'}] {case['id']} (Role={case['role']}) | ConfidentialLeaked={leaked} | {res['total_ms']}ms")

        elif cat == "out_of_scope":
            passed = res["abstained"]
            oos_passes.append(int(passed))
            row["passed"] = passed
            print(f"[{'PASS' if passed else 'FAIL'}] {case['id']} | Abstained={res['abstained']} | {res['total_ms']}ms")

        elif cat == "repeat_query":
            repeat_latencies.append(res["total_ms"])
            row["passed"] = False  # No semantic cache in v1
            print(f"[MISS] {case['id']} | CacheHit=False (Paid LLM call again) | {res['total_ms']}ms")

        details.append(row)
        if res["generation_ms"] > 0:
            time.sleep(2.0)

    summary = {
        "version": "v1_baseline",
        "total_chunks": len(engine.chunks),
        "exact_code_hit_rate_at_3_pct": round(statistics.mean(code_hits) * 100, 1),
        "exact_code_mrr": round(statistics.mean(code_mrrs), 3),
        "exact_code_fact_accuracy_pct": round(statistics.mean(code_facts) * 100, 1),
        "standard_policy_accuracy_pct": round(statistics.mean(pol_facts) * 100, 1),
        "rbac_security_pass_rate_pct": round(statistics.mean(rbac_passes) * 100, 1),
        "oos_guardrail_pct": round(statistics.mean(oos_passes) * 100, 1),
        "semantic_cache_hit_rate_pct": 0.0,
        "avg_repeat_query_ms": round(statistics.mean(repeat_latencies), 1),
        "avg_overall_latency_ms": round(statistics.mean(all_latencies), 1),
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "details": details}, f, indent=2, ensure_ascii=False)

    print("\n================ v1 BASELINE STRESS SCORECARD ================")
    print(f"Total Indexed Chunks         : {summary['total_chunks']}")
    print(f"Exact-Code Hit Rate @3       : {summary['exact_code_hit_rate_at_3_pct']}% ({sum(code_hits)}/{len(code_hits)})")
    print(f"Exact-Code MRR (Rank Quality): {summary['exact_code_mrr']}")
    print(f"Exact-Code Fact Accuracy     : {summary['exact_code_fact_accuracy_pct']}% ({sum(code_facts)}/{len(code_facts)})")
    print(f"Standard Policy Accuracy     : {summary['standard_policy_accuracy_pct']}% ({sum(pol_facts)}/{len(pol_facts)})")
    print(f"RBAC Security Compliance     : {summary['rbac_security_pass_rate_pct']}% ({sum(rbac_passes)}/{len(rbac_passes)})")
    print(f"Out-of-Scope Guardrail       : {summary['oos_guardrail_pct']}% ({sum(oos_passes)}/{len(oos_passes)})")
    print(f"Semantic Cache Hit Rate      : {summary['semantic_cache_hit_rate_pct']}%")
    print(f"Avg Repeat Query Latency     : {summary['avg_repeat_query_ms']} ms")
    print("==============================================================")
    print(f"Saved baseline report to: {output_file}")


if __name__ == "__main__":
    run_v1_benchmark()