import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from secrets import token_urlsafe

from nimbusdesk import app as support
from nimbusdesk.agent import CONFIG
from nimbusdesk.database import database_override, migrate
from nimbusdesk.seed import seed
from tools import experiment


async def exercise(dialogue):
    support.make_client = experiment.lab_http
    experiment.TOKENS["alice"] = os.environ["NIMBUS_TOKEN_ALICE"]
    async with experiment.agent_http() as client:
        if dialogue is None:
            creation = await experiment.api(client, "alice", "POST", "/dialogues")
            dialogue = creation["result"]["dialogue_id"]
        path = f"/dialogues/{dialogue}"
        before = await experiment.api(client, "alice", "GET", path)
        response = await experiment.api(
            client, "alice", "POST", path + "/messages", json={"query": "Какой у нас сейчас тариф?"},
        )
        after = await experiment.api(client, "alice", "GET", path)
        assert "done" in response["events"], response
        assert response["events"]["start"][0]["config"] == CONFIG["version"]
        assert "Team" in response["answer"]
        earlier = before["result"]["turns"]
        later = after["result"]["turns"]
        assert later[:-1] == earlier
        return {
            "dialogue_id": dialogue, "config": CONFIG["version"],
            "before": len(earlier), "after": len(later), "answer": response["answer"],
            "trace_id": response["events"]["start"][0]["trace_id"],
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--dialogue")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(asyncio.run(exercise(args.dialogue)), ensure_ascii=False))
        return

    lab = experiment.Lab()
    with lab.database():
        migrate()
        seed()
        environment = {
            **os.environ,
            "DATABASE_URL": database_override.get(),
            "NIMBUS_TOKEN_ALICE": token_urlsafe(),
            "DOMAIN_URL": "http://domain:8001",
            "OLLAMA_URL": os.environ.get("OLLAMA_URL") or "http://ollama:11434",
        }
        records = []
        for profile in ("baseline", "candidate", "baseline"):
            command = [sys.executable, "-m", "tools.rollout_demo", "--worker"]
            if records:
                command.extend(("--dialogue", records[0]["dialogue_id"]))
            output = subprocess.run(
                command, env={**environment, "NIMBUS_CONFIG": profile},
                check=True, capture_output=True, text=True, encoding="utf-8", timeout=140,
            )
            record = json.loads(output.stdout)
            records.append(record)
            print(record["config"], record["before"], "→", record["after"], flush=True)
    result = {"created_at": experiment.now(), "mode": "fresh application process, shared database", "steps": records}
    (Path("/artifacts") / "rollout.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
