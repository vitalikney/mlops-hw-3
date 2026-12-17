import argparse
import json
import math
from pathlib import Path
from urllib.error import HTTPError
from statistics import mean, median
from urllib.request import urlopen


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)] if ordered else None


def latency(values):
    return {"p50_ms": median(values) if values else None, "p95_ms": percentile(values, 0.95)}


def evaluation(rows):
    repeats, unstable = {}, {}
    used_tools = 0
    needed_tools = 0
    retrieval_hits = citation_hits = annotated_questions = 0
    memory = {"attempts": 0, "structural_pass": 0}
    input_tokens, ttft = [], []
    for row in rows:
        result = row["structural_pass"]
        repeats.setdefault(row["repeat"], []).append(result)
        unstable.setdefault(row["case_id"], []).append(result)
        if row["case_id"].split("-", 1)[0] in ("dev", "eval") and row["case_id"].rsplit("-", 1)[-1] in ("11", "12", "13", "14"):
            memory["attempts"] += 1
            memory["structural_pass"] += int(result)
        for step in row.get("steps", []):
            events = step.get("events", {})
            expected_sources = set(step["expected"].get("expected_sources", []))
            if expected_sources:
                annotated_questions += 1
                ids = {candidate["id"].rsplit("@", 1)[0] for done in events.get("done", [])
                       for candidate in done.get("candidates", [])}
                retrieval_hits += int(expected_sources <= ids)
                citations = {identifier for identifier in expected_sources
                             if f"[{identifier}@" in step.get("answer", "")}
                citation_hits += int(expected_sources <= citations)
            for item in events.get("done", []):
                ttft.append(item["ttft_ms"])
                if "input_tokens" in item:
                    input_tokens.append(item["input_tokens"])
            required = set(step["expected"].get("required_tools", []))
            if required:
                actual = {name for item in events.get("tools", []) for name in item["names"]}
                needed_tools += 1
                used_tools += int(required <= actual)
    return {
        "attempts": len(rows),
        "structural_pass": sum(row["structural_pass"] for row in rows),
        "runner_errors": sum("runner_error" in row for row in rows),
        "by_repeat": {number: [sum(outcomes), len(outcomes)] for number, outcomes in repeats.items()},
        "unstable_cases": [case_id for case_id, outcomes in unstable.items() if len(set(outcomes)) > 1],
        "sources": [sum(row.get("sources", {}).get("hits", 0) for row in rows),
                    sum(row.get("sources", {}).get("questions", 0) for row in rows)],
        "raw_top_k": [retrieval_hits, annotated_questions],
        "answer_citations": [citation_hits, annotated_questions],
        "tools": [used_tools, needed_tools],
        "memory": memory,
        "first_text": latency(ttft),
        "input_tokens_per_measured_message": round(mean(input_tokens), 1) if input_tokens else None,
        "semantic_pending": sum(row.get("semantic_review") == "pending" for row in rows),
    }


def load_result(rows):
    measured = [row for row in rows if row.get("warmup") is False]
    successful = [row for row in measured if row["success"]]
    times = [row["wall_seconds"] for row in rows if "wall_seconds" in row]
    tokens = [row["metrics"]["input_tokens"] for row in successful if "input_tokens" in row["metrics"]]
    return {
        "attempts": len(measured), "success": len(successful), "errors": len(measured) - len(successful),
        "concurrency": measured[0]["concurrency"] if measured else None,
        "first_text": latency([row["metrics"]["ttft_ms"] for row in successful]),
        "server_duration": latency([row["metrics"]["duration_ms"] for row in successful]),
        "client_duration_all": latency([row["client_ms"] for row in measured]),
        "throughput_per_second": round(len(measured) / times[-1], 3) if times else None,
        "input_tokens_per_measured_success": round(mean(tokens), 1) if tokens else None,
    }


def trace_ids(rows):
    for row in rows:
        for step in row.get("steps", [row]):
            for item in step.get("events", {}).get("start", []):
                if item.get("trace_id"):
                    yield row.get("case_id", row.get("index", "request")), item["trace_id"]


def save_traces(destination, items, jaeger, cases):
    destination.mkdir(exist_ok=True)
    for label, trace_id in items:
        if cases and label not in cases:
            continue
        try:
            with urlopen(f"{jaeger.rstrip('/')}/api/traces/{trace_id}", timeout=8) as response:
                data = json.load(response)
        except HTTPError as error:
            if error.code != 404:
                raise
            print(f"Trace {trace_id} is unavailable in Jaeger")
            continue
        if data.get("data"):
            (destination / f"{label}-{trace_id}.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--gate-own", action="store_true")
    parser.add_argument("--export-traces", nargs="*", metavar="CASE")
    parser.add_argument("--jaeger", default="http://localhost:16686")
    args = parser.parse_args()
    failed = False
    for run in args.runs:
        if run.is_file():
            if args.export_traces is None:
                parser.error("A trace examples file requires --export-traces")
            examples = json.loads(run.read_text(encoding="utf-8"))["examples"]
            save_traces(run.parent / "traces", ((item["case_id"], item["trace_id"]) for item in examples),
                        args.jaeger, args.export_traces)
            continue
        rows = read_jsonl(run / "attempts.jsonl")
        summary = evaluation(rows) if run.name.startswith("eval-") else load_result(rows)
        print(run.name, json.dumps(summary, ensure_ascii=False))
        if args.export_traces is not None:
            save_traces(run / "traces", trace_ids(rows), args.jaeger, args.export_traces)
        if args.gate_own and (summary["attempts"] != 12 or summary["structural_pass"] != 12):
            failed = True
    if failed:
        parser.exit(1, "Release gate failed: required regression cases did not pass.\n")


if __name__ == "__main__":
    main()
