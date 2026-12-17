import asyncio
import json
import os
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
from opentelemetry import trace

from nimbusdesk import app as support
from nimbusdesk.agent import CONFIG
from nimbusdesk.database import migrate
from nimbusdesk.knowledge import index_current
from nimbusdesk.seed import seed
from nimbusdesk.telemetry import span
from tools.experiment import Lab, LabTransport, TOKENS, agent_http, api, fault, lab_http, now


class SlowModelTransport(LabTransport):
    async def handle_async_request(self, request):
        if request.url.host == "ollama":
            await asyncio.sleep(2)
        return await super().handle_async_request(request)


def slow_model_http():
    return httpx.AsyncClient(transport=SlowModelTransport(), trust_env=False)


async def demonstrate():
    os.environ.update({f"NIMBUS_TOKEN_{name.upper()}": value for name, value in TOKENS.items()})
    os.environ.update(DOMAIN_WRITE_TOKEN=uuid4().hex, DOMAIN_URL="http://domain:8001",
                      OLLAMA_URL="http://ollama:11434")
    support.make_client = lab_http
    records = []
    lab = Lab()
    with lab.database():
        migrate()
        seed()
        index_current()
        async with agent_http() as client:
            created = await api(client, "alice", "POST", "/dialogues")
            base = f"/dialogues/{created['result']['dialogue_id']}"
            ordinary = await api(
                client, "alice", "POST", base + "/messages",
                json={"query": "Какой лимит загрузки файла на Team?"},
            )
            assert "[upload_limits@2]" in ordinary["answer"], ordinary["answer"]
            records.append({"case_id": "public-source",
                            "trace_id": ordinary["events"]["start"][0]["trace_id"],
                            "result": ordinary})
            proposal = await api(client, "alice", "POST", base + "/proposals", json={
                "service_id": "upload", "subject": "Проверка повтора", "priority": "P2",
                "description": "Тестовый черновик для контролируемого обрыва ответа.",
            })
            identifier = proposal["result"]["proposal_id"]
            fixture = {"type": "lost_write_response_once", "fired": False}
            marker = fault.set(fixture)
            try:
                with span("demo.confirmation", scenario="lost response after commit"):
                    trace_id = trace.get_current_span().get_span_context().trace_id
                    confirmed = await api(
                        client, "alice", "POST", base + f"/proposals/{identifier}/confirm",
                        headers={"Idempotency-Key": "trace-confirm"},
                    )
            finally:
                fault.reset(marker)
            assert confirmed["http"] == 200 and fixture["fired"]
            records.append({"case_id": "lost-response", "trace_id": f"{trace_id:032x}",
                            "fault_fired": True, "result": confirmed})

            with patch.object(support, "make_client", slow_model_http), patch.dict(CONFIG, request_timeout=0.1):
                timed = await api(
                    client, "alice", "POST", base + "/messages",
                    json={"query": "Какой у нас сейчас тариф?"},
                )
            assert timed["events"]["error"][0]["code"] == "timeout"
            records.append({"case_id": "deadline", "trace_id": timed["events"]["start"][0]["trace_id"],
                            "result": timed})
    version = CONFIG["version"].split("/", 1)[0]
    target = Path("/artifacts") / f"trace-examples-{version}.json"
    target.write_text(json.dumps({"created_at": now(), "examples": records}, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    print(target)


if __name__ == "__main__":
    asyncio.run(demonstrate())
