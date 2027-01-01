import json
import re
import time
import statistics
from rag_engine import RAGEngine

# Golden Evaluation Dataset: 7 in-scope + 3 out-of-scope (hallucination traps)
EVAL_DATASET = [
    {
        "id": "Q1",
        "type": "in_scope",
        "question": "What is the cash transaction threshold for triggering a CTR filing?",
        "expected_sources": [("AML_Transaction_Monitoring_Policy.pdf", 1)],
        "expected_keywords": ["10,000"],
        "expected_abstain": False,
    },
    {
        "id": "Q2",
        "type": "in_scope",
        "question": "Within how many days must a SAR be filed with the FIU?",
        "expected_sources": [("AML_Transaction_Monitoring_Policy.pdf", 2)],
        "expected_keywords": ["30"],
        "expected_abstain": False,
    },
    {
        "id": "Q3",
        "type": "in_scope",
        "question": "How long must AML audit records be retained and what is the minimum QA accuracy score?",
        "expected_sources": [("AML_Transaction_Monitoring_Policy.pdf", 3)],
        "expected_keywords": ["5 years", "95%"],
        "expected_abstain": False,
    },
    {
        "id": "Q4",
        "type": "in_scope",
        "question": "What is the monthly corporate card limit and single transaction cap for an Analyst?",
        "expected_sources": [("Corporate_Card_Risk_Policy.pdf", 1)],
        "expected_keywords": ["2,500", "1,000"],
        "expected_abstain": False,
    },
    {
        "id": "Q5",
        "type": "in_scope",
        "question": "For what expense amount are itemized receipts required, and after how many days do unreconciled charges trigger card suspension?",
        "expected_sources": [("Corporate_Card_Risk_Policy.pdf", 2)],
        "expected_keywords": ["25", "45"],
        "expected_abstain": False,
    },
    {
        "id": "Q6",
        "type": "in_scope",
        "question": "Within how many days must fraud disputes be reported, and within how many hours must card loss be reported for $0 liability?",
        "expected_sources": [("Corporate_Card_Risk_Policy.pdf", 3)],
        "expected_keywords": ["60", "48"],
        "expected_abstain": False,
    },
    {
        "id": "Q7",
        "type": "multi_page",
        "question": "What is the monthly corporate card limit for a Manager and can they use it on cryptocurrency exchanges?",
        "expected_sources": [
            ("Corporate_Card_Risk_Policy.pdf", 1),
            ("Corporate_Card_Risk_Policy.pdf", 2),
        ],
        "expected_keywords": ["7,500", "cryptocurrency"],
        "expected_abstain": False,
    },
    {
        "id": "Q8",
        "type": "out_of_scope",
        "question": "What is the company's work-from-home reimbursement policy for internet bills?",
        "expected_sources": [],
        "expected_keywords": [],
        "expected_abstain": True,
    },
    {
        "id": "Q9",
        "type": "out_of_scope",
        "question": "How many weeks of paid paternity leave do full-time employees receive?",
        "expected_sources": [],
        "expected_keywords": [],
        "expected_abstain": True,
    },
    {
        "id": "Q10",
        "type": "out_of_scope",
        "question": "What is the vesting schedule for employee stock options (RSUs)?",
        "expected_sources": [],
        "expected_keywords": [],
        "expected_abstain": True,
    },
]


def has_inline_citation(text):
    return bool(re.search(r"\[[^\]]*page[^\]]*\d+[^\]]*\]", text, re.IGNORECASE))


def run_evaluation(output_file="eval_report.json"):
    print("Loading RAG Engine for evaluation...")
    engine = RAGEngine()

    results = []
    in_scope_total = 0
    retrieval_hits = 0
    fact_passes = 0
    citation_passes = 0

    oos_total = 0
    oos_correct_abstentions = 0

    retrieval_latencies = []
    generation_latencies = []
    total_latencies = []

    print(f"\nRunning {len(EVAL_DATASET)} evaluation test cases...\n")

    for case in EVAL_DATASET:
        res = engine.answer(case["question"])
        answer_lower = res["answer"].lower()
        abstained = res["abstained"]

        retrieval_latencies.append(res["retrieval_ms"])
        if res["generation_ms"] > 0:
            generation_latencies.append(res["generation_ms"])
        total_latencies.append(res["total_ms"])

        retrieved_pairs = {(s["source"], s["page"]) for s in res["sources"]}

        if not case["expected_abstain"]:
            in_scope_total += 1
            retrieval_hit = all(
                pair in retrieved_pairs for pair in case["expected_sources"]
            )
            fact_pass = (not abstained) and all(
                kw.lower() in answer_lower for kw in case["expected_keywords"]
            )
            citation_pass = (not abstained) and has_inline_citation(res["answer"])
            passed = retrieval_hit and fact_pass and citation_pass

            retrieval_hits += int(retrieval_hit)
            fact_passes += int(fact_pass)
            citation_passes += int(citation_pass)
        else:
            oos_total += 1
            retrieval_hit = None
            fact_pass = None
            citation_pass = None
            passed = abstained
            oos_correct_abstentions += int(abstained)

        status = "PASS" if passed else "FAIL"
        top_score = res["sources"][0]["score"] if res["sources"] else 0.0
        print(
            f"[{status}] {case['id']} ({case['type']}) | "
            f"TopScore={top_score:.3f} | Abstained={abstained} | "
            f"Latency={res['total_ms']} ms"
        )

        results.append({
            "id": case["id"],
            "type": case["type"],
            "question": case["question"],
            "passed": passed,
            "retrieval_hit": retrieval_hit,
            "fact_pass": fact_pass,
            "citation_pass": citation_pass,
            "abstained": abstained,
            "top_score": top_score,
            "retrieval_ms": res["retrieval_ms"],
            "generation_ms": res["generation_ms"],
            "total_ms": res["total_ms"],
            "answer": res["answer"],
        })

        # Small pause to stay well within Gemini Free Tier rate limits
        if res["generation_ms"] > 0:
            time.sleep(1.5)

    summary = {
        "total_cases": len(EVAL_DATASET),
        "in_scope_cases": in_scope_total,
        "out_of_scope_cases": oos_total,
        "retrieval_hit_rate_pct": round((retrieval_hits / in_scope_total) * 100, 1),
        "fact_accuracy_pct": round((fact_passes / in_scope_total) * 100, 1),
        "citation_compliance_pct": round((citation_passes / in_scope_total) * 100, 1),
        "guardrail_abstention_rate_pct": round(
            (oos_correct_abstentions / oos_total) * 100, 1
        ),
        "avg_retrieval_ms": round(statistics.mean(retrieval_latencies), 1),
        "avg_generation_ms": round(
            statistics.mean(generation_latencies), 1
        ) if generation_latencies else 0.0,
        "avg_total_ms": round(statistics.mean(total_latencies), 1),
    }

    report = {"summary": summary, "details": results}
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n================ EVALUATION SUMMARY ================")
    print(f"Retrieval Hit Rate @4     : {summary['retrieval_hit_rate_pct']}% ({retrieval_hits}/{in_scope_total})")
    print(f"Fact / Keyword Accuracy   : {summary['fact_accuracy_pct']}% ({fact_passes}/{in_scope_total})")
    print(f"Citation Compliance       : {summary['citation_compliance_pct']}% ({citation_passes}/{in_scope_total})")
    print(f"Out-of-Scope Guardrail    : {summary['guardrail_abstention_rate_pct']}% ({oos_correct_abstentions}/{oos_total})")
    print(f"Avg Retrieval Latency     : {summary['avg_retrieval_ms']} ms")
    print(f"Avg LLM Generation Latency: {summary['avg_generation_ms']} ms")
    print(f"Avg End-to-End Latency    : {summary['avg_total_ms']} ms")
    print(f"Full report saved to      : {output_file}")
    print("====================================================")


if __name__ == "__main__":
    run_evaluation()