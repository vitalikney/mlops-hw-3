import argparse
import hashlib
import json
from pathlib import Path

from tools.results import read_jsonl


def group_attempts(paths):
    grouped = {}
    for path in paths:
        for row in read_jsonl(path / "attempts.jsonl"):
            messages = [
                {"question": step["expected"]["text"], "answer": step.get("answer", ""),
                 "facts": step["expected"].get("required_facts", []),
                 "sources": step["expected"].get("expected_sources", [])}
                for step in row.get("steps", []) if step["expected"]["operation"] == "message"
            ]
            raw = json.dumps([row["case_id"], messages], ensure_ascii=False, sort_keys=True)
            review_id = hashlib.sha256(raw.encode()).hexdigest()[:12]
            entry = grouped.setdefault(review_id, {
                "case": row["case_id"], "messages": messages, "attempts": [],
            })
            entry["attempts"].append({
                "run": path.name, "repeat": row["repeat"], "structural_pass": row["structural_pass"],
            })
    return grouped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--case", action="append")
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    groups = group_attempts(args.runs)
    if args.reviews:
        reviews = {row["review_id"]: row for row in read_jsonl(args.reviews)}
        stats = {}
        for review, entry in groups.items():
            for attempt in entry["attempts"]:
                run = stats.setdefault(attempt["run"], {
                    "full_scenario": 0, "full": 0, "partial": 0, "error": 0, "pending": 0,
                })
                grade = reviews.get(review, {}).get("grade", "pending")
                run[grade] += 1
                if grade == "full" and attempt["structural_pass"]:
                    run["full_scenario"] += 1
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return
    for review, entry in sorted(groups.items(), key=lambda item: item[1]["case"]):
        if args.case and entry["case"] not in args.case:
            continue
        print(f"\n{entry['case']} {review} ({len(entry['attempts'])} attempts)")
        for step in entry["messages"]:
            print(step["question"])
            print("Ожидается:", " / ".join(step["facts"] + step["sources"]))
            print(step["answer"] or "[нет текста]")


if __name__ == "__main__":
    main()
