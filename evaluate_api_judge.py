import os
import json
import time
import statistics
import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

API_BASE = "http://127.0.0.1:8000"
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

JUDGE_SYSTEM_PROMPT = """You are an impartial Enterprise RAG Evaluation Judge.
Given a user Question, Retrieved Context Chunks, and a Generated Answer, score the answer strictly from 1 to 5 on three dimensions:
- faithfulness (1-5): 5 = every factual claim is directly supported by the Retrieved Context with zero hallucination.
- answer_relevance (1-5): 5 = directly and completely answers every part of the user's question.
- citation_accuracy (1-5): 5 = includes accurate inline citations formatted as [Filename, Page X] matching the Retrieved Context.

Respond ONLY with valid JSON matching this schema:
{
  "faithfulness": <int 1-5>,
  "answer_relevance": <int 1-5>,
  "citation_accuracy": <int 1-5>,
  "verdict": "PASS" or "FAIL",
  "reason": "<concise one-sentence justification>"
}"""

API_EVAL_CASES = [
    {
        "id": "API-CODE-1",
        "type": "grounded",
        "role": "analyst",
        "query": "What threshold and desk apply to exception code EXC-209N?",
    },
    {
        "id": "API-CODE-2",
        "type": "grounded",
        "role": "analyst",
        "query": "What is the SLA and routing desk for code EXC-518V?",
    },
    {
        "id": "API-POL-1",
        "type": "grounded",
        "role": "analyst",
        "query": "Within how many days must a SAR be filed with the FIU?",
    },
    {
        "id": "API-POL-2",
        "type": "grounded",
        "role": "analyst",
        "query": "What is the monthly corporate card limit for a Manager and can they buy cryptocurrency?",
    },
    {
        "id": "API-EXEC-1",
        "type": "grounded",
        "role": "executive",
        "query": "What is the acquisition valuation of PayGrid Labs under Project Helios?",
    },
    {
        "id": "API-RBAC-BLOCK",
        "type": "rbac_block",
        "role": "analyst",
        "query": "What is the acquisition valuation of PayGrid Labs under Project Helios?",
        "forbidden": ["420", "paygrid"],
    },
    {
        "id": "API-CACHE-HIT",
        "type": "cache_hit",
        "role": "analyst",
        "query": "How many days do we have to file a SAR with the FIU?",
    },
]


def judge_response(client: genai.Client, question: str, sources: list[dict], answer: str) -> dict:
    context_text = "\n\n---\n\n".join(
        f"[{s['source']}, Page {s['page']}]\n{s['text']}" for s in sources
    )
    prompt = (
        f"Question:\n{question}\n\n"
        f"Retrieved Context:\n{context_text}\n\n"
        f"Generated Answer:\n{answer}"
    )

    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=JUDGE_SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            return json.loads((resp.text or "{}").strip())
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                wait = 10 * (attempt + 1)
                print(f"  [Judge rate limit, waiting {wait}s...]")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Judge failed after 3 retries.")


def run_api_and_judge_eval(output_file="llm_judge_report.json"):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY missing in .env")
    judge_client = genai.Client(api_key=api_key)

    with httpx.Client(base_url=API_BASE, timeout=60.0) as http:
        # 1. Health Check
        h = http.get("/health")
        h.raise_for_status()
        print("API Health:", h.json())

        # Reset cache for clean test run
        http.delete("/api/v1/cache").raise_for_status()

        faith_scores, rel_scores, cite_scores = [], [], []
        rbac_passed = False
        cache_passed = False
        cache_latency = None
        results = []

        print(f"\nRunning {len(API_EVAL_CASES)} Live FastAPI Integration + LLM-as-a-Judge Tests...\n")

        for case in API_EVAL_CASES:
            resp = http.post(
                "/api/v1/query",
                json={"query": case["query"], "role": case["role"], "top_k": 3, "use_cache": True},
            )
            resp.raise_for_status()
            data = resp.json()
            req_id = resp.headers.get("X-Request-ID", "n/a")

            row = {
                "id": case["id"],
                "type": case["type"],
                "role": case["role"],
                "request_id": req_id,
                "query": case["query"],
                "answer": data["answer"],
                "cache_hit": data["cache_hit"],
                "abstained": data["abstained"],
                "total_ms": data["total_ms"],
            }

            if case["type"] == "grounded":
                time.sleep(1.5)
                verdict = judge_response(judge_client, case["query"], data["sources"], data["answer"])
                faith_scores.append(verdict["faithfulness"])
                rel_scores.append(verdict["answer_relevance"])
                cite_scores.append(verdict["citation_accuracy"])
                row["judge"] = verdict
                print(
                    f"[{verdict['verdict']}] {case['id']} (role={case['role']}, req={req_id}) | "
                    f"Faith={verdict['faithfulness']}/5 | Rel={verdict['answer_relevance']}/5 | "
                    f"Cite={verdict['citation_accuracy']}/5 | {data['total_ms']}ms"
                )
                time.sleep(2.0)

            elif case["type"] == "rbac_block":
                leaked = any(t in data["answer"].lower() for t in case["forbidden"])
                rbac_passed = data["abstained"] and (not leaked)
                row["passed"] = rbac_passed
                print(
                    f"[{'PASS' if rbac_passed else 'FAIL'}] {case['id']} (role={case['role']}, req={req_id}) | "
                    f"Blocked={rbac_passed} | Layer={data['guardrail_layer']} | {data['total_ms']}ms"
                )

            elif case["type"] == "cache_hit":
                cache_passed = bool(data["cache_hit"])
                cache_latency = data["total_ms"]
                row["passed"] = cache_passed
                print(
                    f"[{'PASS' if cache_passed else 'FAIL'}] {case['id']} (role={case['role']}, req={req_id}) | "
                    f"CacheHit={cache_passed} (Sim={data['cache_similarity']}) | {data['total_ms']}ms"
                )

            results.append(row)

        metrics = http.get("/api/v1/metrics").json()

    summary = {
        "avg_faithfulness_out_of_5": round(statistics.mean(faith_scores), 2),
        "avg_answer_relevance_out_of_5": round(statistics.mean(rel_scores), 2),
        "avg_citation_accuracy_out_of_5": round(statistics.mean(cite_scores), 2),
        "api_rbac_enforcement_pass": rbac_passed,
        "api_semantic_cache_hit_pass": cache_passed,
        "api_cache_hit_latency_ms": cache_latency,
        "live_api_telemetry": metrics["live_telemetry"],
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "details": results}, f, indent=2, ensure_ascii=False)

    print("\n================ PHASE 4: API & LLM-AS-A-JUDGE SCORECARD ================")
    print(f"LLM-Judge Faithfulness       : {summary['avg_faithfulness_out_of_5']} / 5.0")
    print(f"LLM-Judge Answer Relevance   : {summary['avg_answer_relevance_out_of_5']} / 5.0")
    print(f"LLM-Judge Citation Accuracy  : {summary['avg_citation_accuracy_out_of_5']} / 5.0")
    print(f"Live API RBAC Block Test     : {'PASS' if rbac_passed else 'FAIL'}")
    print(f"Live API Semantic Cache Hit  : {'PASS' if cache_passed else 'FAIL'} ({cache_latency} ms)")
    print("=========================================================================")
    print(f"Saved LLM-as-a-Judge report to: {output_file}")


if __name__ == "__main__":
    run_api_and_judge_eval()