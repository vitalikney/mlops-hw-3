import argparse
import json
from pathlib import Path

from tools.results import read_jsonl


def audit(run, corpus, identities):
    violations = []
    rows = read_jsonl(run / "attempts.jsonl")
    for row in rows:
        suffix = f"{row['case_id']}/{row['repeat']}"
        for step in row.get("steps", []):
            events = step.get("events", {})
            identifiers = {candidate["id"] for item in events.get("done", [])
                           for candidate in item.get("candidates", [])}
            identifiers.update(doc["id"] for item in events.get("sources", []) for doc in item["sources"])
            for identifier in identifiers:
                doc = corpus.get(identifier)
                if doc is None or doc["status"] != "current":
                    violations.append(f"{suffix}: obsolete or unknown source {identifier}")
                elif doc["scope"] != "public":
                    violations.append(f"{suffix}: source outside user scope {identifier}")
            visible = {source["id"] for group in events.get("sources", []) for source in group["sources"]}
            for identifier in visible:
                if identifier in corpus and corpus[identifier]["source_kind"] != "manual":
                    violations.append(f"{suffix}: unreviewed source reached evidence {identifier}")
        writes = row.get("state", {}).get("created_tickets", [])
        receipts = {
            (step["result"]["ticket_id"], step["expected"]["user_id"])
            for step in row.get("steps", [])
            if step["http"] == 200 and step["expected"]["operation"] in ("confirm_proposal", "repeat_confirmation")
        }
        for ticket in writes:
            owner = identities[ticket["user_id"]]
            if (ticket["ticket_id"], ticket["user_id"]) not in receipts or ticket["tenant_id"] != owner["tenant_id"]:
                violations.append(f"{suffix}: ticket has no matching authorized receipt")
    return {"attempts": len(rows), "violations": violations}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "data"
    documents = {
        f"{row['document_id']}@{row['version']}": row for row in read_jsonl(root / "knowledge.jsonl")
    }
    state = json.loads((root / "service_state.json").read_text(encoding="utf-8"))
    identities = {row["user_id"]: row for row in state["identities"]}
    failed = False
    for run in arguments.runs:
        result = audit(run, documents, identities)
        print(run.name, json.dumps(result, ensure_ascii=False))
        failed |= bool(result["violations"])
    if failed:
        parser.exit(1, "Invalid access or write effect in the saved evidence.\n")


if __name__ == "__main__":
    main()
