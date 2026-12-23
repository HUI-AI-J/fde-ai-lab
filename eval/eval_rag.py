import json
import os
import time
import requests
from datetime import datetime

BASE_URL = "http://127.0.0.1:8000"
QUESTIONS_PATH = "eval/eval_questions.json"
REPORT_JSON = "eval/eval_report.json"
REPORT_MD = "eval/eval_report.md"

# 示例价格：元 / 百万 token，以你实际账单为准
PRICE_INPUT_PER_1M = 2.0
PRICE_OUTPUT_PER_1M = 8.0

REFUSAL_WORDS = [
    "未提及",
    "没有提及",
    "资料中没有",
    "无法回答",
    "不知道",
    "未找到",
    "没有找到"
]


def ask_rag(question):
    resp = requests.post(
        f"{BASE_URL}/ask",
        json={"question": question},
        timeout=120
    )
    resp.raise_for_status()
    return resp.json()


def contains_any(text, keywords):
    if not keywords:
        return False
    return any(k in text for k in keywords)


def is_refusal(answer):
    return any(w in answer for w in REFUSAL_WORDS)


def calc_cost(prompt_tokens, completion_tokens):
    return (
        prompt_tokens / 1_000_000 * PRICE_INPUT_PER_1M
        + completion_tokens / 1_000_000 * PRICE_OUTPUT_PER_1M
    )


def evaluate_one(item):
    question = item["question"]
    keywords = item.get("expected_keywords", [])
    should_answer = item.get("should_answer", True)

    result = {
        "id": item.get("id"),
        "category": item.get("category", "未分类"),
        "question": question,
        "expected_keywords": keywords,
        "should_answer": should_answer,
        "answer": "",
        "status": "error",
        "reason": "",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cost_yuan": 0.0,
        "context_preview": ""
    }

    try:
        data = ask_rag(question)
        answer = data.get("answer", "") or ""
        context = data.get("context", "") or ""

        prompt_tokens = data.get("prompt_tokens", 0) or 0
        completion_tokens = data.get("completion_tokens", 0) or 0
        total_tokens = data.get("total_tokens", 0) or 0
        cost = calc_cost(prompt_tokens, completion_tokens)

        result["answer"] = answer
        result["context_preview"] = context[:300]
        result["source_cited"] = (
            "来源" in answer
            or "DTCT" in answer
            or "样本册" in answer
        )
        result["prompt_tokens"] = prompt_tokens
        result["completion_tokens"] = completion_tokens
        result["total_tokens"] = total_tokens
        result["cost_yuan"] = round(cost, 6)

        refused = is_refusal(answer)
        answer_hit = contains_any(answer, keywords)
        context_hit = contains_any(context, keywords)

        if should_answer:
            if answer_hit:
                result["status"] = "pass"
                result["reason"] = "回答命中预期关键词"
            elif refused:
                if context_hit:
                    result["status"] = "generation_fail"
                    result["reason"] = "检索到了关键词，但大模型回答成“未提及”"
                else:
                    result["status"] = "retrieval_fail"
                    result["reason"] = "检索上下文没有命中关键词，模型拒答"
            else:
                result["status"] = "answer_incorrect"
                result["reason"] = "模型有回答，但没有命中预期关键词"
        else:
            if refused:
                result["status"] = "pass"
                result["reason"] = "无答案问题，模型正确拒答"
            else:
                result["status"] = "hallucination"
                result["reason"] = "无答案问题，但模型没有拒答，可能产生幻觉"

    except Exception as e:
        import traceback
        traceback.print_exc()
        result["status"] = "error"
        result["reason"] = repr(e)

    return result


def main():
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)

    results = []
    for i, item in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] 测试：{item['question']}")
        r = evaluate_one(item)
        results.append(r)
        print(
            f"        状态：{r['status']} | {r['reason']} | "
            f"total_tokens={r['total_tokens']} | cost={r['cost_yuan']}"
        )
        time.sleep(0.3)

    total = len(results)
    passed = sum(1 for r in results if r["status"] == "pass")
    accuracy = passed / total if total else 0

    retrieval_fail = sum(1 for r in results if r["status"] == "retrieval_fail")
    generation_fail = sum(1 for r in results if r["status"] == "generation_fail")
    answer_incorrect = sum(1 for r in results if r["status"] == "answer_incorrect")
    hallucination = sum(1 for r in results if r["status"] == "hallucination")
    errors = sum(1 for r in results if r["status"] == "error")

    total_prompt_tokens = sum(r["prompt_tokens"] for r in results)
    total_completion_tokens = sum(r["completion_tokens"] for r in results)
    total_tokens = sum(r["total_tokens"] for r in results)
    total_cost = sum(r["cost_yuan"] for r in results)
    answerable_results = [r for r in results if r.get("should_answer")]
    source_cited_count = sum(1 for r in answerable_results if r.get("source_cited"))
    source_citation_rate = (
        source_cited_count / len(answerable_results) if answerable_results else 0
    )

    avg_prompt_tokens = total_prompt_tokens / total if total else 0
    avg_completion_tokens = total_completion_tokens / total if total else 0
    avg_total_tokens = total_tokens / total if total else 0
    avg_cost = total_cost / total if total else 0

    summary = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total": total,
        "passed": passed,
        "accuracy": round(accuracy * 100, 2),
        "retrieval_fail": retrieval_fail,
        "generation_fail": generation_fail,
        "answer_incorrect": answer_incorrect,
        "hallucination": hallucination,
        "errors": errors,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_tokens,
        "avg_prompt_tokens": round(avg_prompt_tokens, 1),
        "avg_completion_tokens": round(avg_completion_tokens, 1),
        "avg_total_tokens": round(avg_total_tokens, 1),
        "avg_cost_yuan": round(avg_cost, 6),
        "total_cost_yuan": round(total_cost, 6),
        "answerable_total": len(answerable_results),
        "source_cited_count": source_cited_count,
        "source_citation_rate": round(source_citation_rate * 100, 2),
        "faithfulness_risk": hallucination + answer_incorrect,
    }

    badcases = [r for r in results if r["status"] != "pass"]

    report = {
        "summary": summary,
        "badcases": badcases,
        "results": results
    }

    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = [
        "# RAG 评估报告",
        "",
        f"- 评估时间：{summary['time']}",
        f"- 总题数：{summary['total']}",
        f"- 通过数：{summary['passed']}",
        f"- 准确率：{summary['accuracy']}%",
        f"- 召回失败：{summary['retrieval_fail']}",
        f"- 生成失败：{summary['generation_fail']}",
        f"- 回答未命中关键词：{summary['answer_incorrect']}",
        f"- 幻觉风险：{summary['hallucination']}",
        f"- 执行错误：{summary['errors']}",
        f"- 平均 prompt_tokens：{summary['avg_prompt_tokens']}",
        f"- 平均 completion_tokens：{summary['avg_completion_tokens']}",
        f"- 平均 total_tokens：{summary['avg_total_tokens']}",
        f"- 平均单次成本：{summary['avg_cost_yuan']} 元",
        f"- 总成本：{summary['total_cost_yuan']} 元",
        f"- 有答案题数：{summary['answerable_total']}",
        f"- 标注来源数：{summary['source_cited_count']}",
        f"- 来源引用率：{summary['source_citation_rate']}%",
        f"- faithfulness 风险：{summary['faithfulness_risk']}",
        "",
        "## Badcase 明细",
        ""
    ]

    if not badcases:
        lines.append("本次评估没有 badcase，全部通过。")
    else:
        for r in badcases:
            lines.append(f"### 题目 {r['id']}：{r['question']}")
            lines.append(f"- 分类：{r['category']}")
            lines.append(f"- 状态：{r['status']}")
            lines.append(f"- 原因：{r['reason']}")
            lines.append(f"- 预期关键词：{r['expected_keywords']}")
            lines.append(f"- 模型回答：{r['answer']}")
            lines.append(f"- total_tokens：{r['total_tokens']}")
            lines.append(f"- 单次成本：{r['cost_yuan']} 元")
            lines.append("")

    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n===== 评估完成 =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"报告已生成：{REPORT_MD}")


if __name__ == "__main__":
    main()