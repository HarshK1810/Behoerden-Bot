import json
import pathlib
import sys

sys.path.insert(0, "app")
from retriever import Retriever  # noqa: E402

questions = [json.loads(l) for l in pathlib.Path("eval/questions.jsonl").open(encoding="utf-8") if l.strip()]
r = Retriever()

print(f"{len(questions)} questions\n")
print(f"{'mode':<15}{'hit@1':>8}{'hit@5':>8}{'MRR':>8}")
for mode in ["dense", "hybrid", "hybrid_rerank"]:
    hit1 = hit5 = mrr = 0
    for q in questions:
        urls = [c["url"] for c in r.search(q["question"], k=5, mode=mode)]
        expected = q.get("expected_urls") or [q["expected_url"]]
        ranks = [urls.index(u) + 1 for u in expected if u in urls]
        if ranks:
            rank = min(ranks)
            hit5 += 1
            hit1 += rank == 1
            mrr += 1 / rank
        elif mode == "hybrid_rerank":
            print(f"  MISS: {q['question']}")
            print(f"        top result: {urls[0] if urls else '(nothing)'}")
    n = len(questions)
    print(f"{mode:<15}{hit1 / n:>8.0%}{hit5 / n:>8.0%}{mrr / n:>8.2f}")