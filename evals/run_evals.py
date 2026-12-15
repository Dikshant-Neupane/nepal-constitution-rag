import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.rag import answer, load_index  # noqa: E402


def main(top_k: int = 5) -> dict:
    index = load_index(Path(__file__).resolve().parents[1] / "data")
    cases = json.loads((Path(__file__).parent / "golden.json").read_text())
    answerable = [c for c in cases if not c.get("unanswerable")]
    unanswerable = [c for c in cases if c.get("unanswerable")]
    hits, rr = 0, 0.0
    for case in answerable:
        results = index.search(case["question"], top_k)
        rank = next((i + 1 for i, (c, _) in enumerate(results)
                     if all(e in c.text.lower() for e in case["expect"])), None)
        if rank:
            hits += 1
            rr += 1 / rank
        print(f"{'HIT ' if rank else 'MISS'} rank={rank} {case['question']}")
    abstained = sum(answer(index, c["question"])["refused"] for c in unanswerable)
    report = {
        "chunks": len(index.chunks),
        f"hit@{top_k}": round(hits / len(answerable), 3),
        "mrr": round(rr / len(answerable), 3),
        "abstention_on_unanswerable": f"{abstained}/{len(unanswerable)}",
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
