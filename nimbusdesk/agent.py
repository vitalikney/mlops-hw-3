import asyncio
import json
import logging
import os
import re
import tomllib
from contextlib import aclosing
from pathlib import Path
from time import monotonic
from typing import Literal

import anyio
import httpx
import psycopg
from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field
from opentelemetry import trace

from nimbusdesk.dialogues import finish_turn
from nimbusdesk.grounding import (
    NO_EVIDENCE, POLICY_QUERIES, asks_actual_plan, policy_answer, policy_for, relevant_passages,
)
from nimbusdesk.knowledge import NOTE_CODE, search
from nimbusdesk.memory import recall
from nimbusdesk.proposals import ProposalConflict, get_latest_proposal, save_proposal
from nimbusdesk.support import domain_get, event, stream_chat
from nimbusdesk.telemetry import current_usage, elapsed, model_metrics, model_span, span
from nimbusdesk.ticket_models import TicketDraft

logger = logging.getLogger(__name__)

with Path(__file__).with_name("dialogue.toml").open("rb") as file:
    CONFIG = tomllib.load(file)
PROFILE = os.getenv("NIMBUS_CONFIG", "baseline")
if PROFILE not in {"baseline", "candidate"}:
    raise ValueError("NIMBUS_CONFIG must be baseline or candidate")
CONFIG["version"] += f"/{PROFILE}"
CONFIG["source_limit"] = CONFIG.pop("source_limits")[PROFILE]


class ReadPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    account: bool = Field(strict=True)
    service: Literal["upload", "auth", "search"] | None
    ticket_id: str | None = Field(pattern=r"^T[0-9]{1,12}$")
    knowledge_query: str | None = Field(min_length=1, max_length=250)


class PassageChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passage: int | None = Field(ge=0)


class Account(BaseModel):
    tenant_id: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class ServiceStatus(BaseModel):
    service_id: Literal["upload", "auth", "search"]
    region: str
    status: Literal["operational", "degraded", "outage"]
    incident_id: str | None
    description: str


class Ticket(BaseModel):
    ticket_id: str
    subject: str
    description: str
    priority: Literal["P1", "P2", "P3"]
    status: str


def trim_history(history):
    remaining = CONFIG["history_chars"]
    included = []
    for turn in reversed(history):
        question = turn["question"][:remaining // 2]
        answer = turn["answer"][:remaining - len(question)]
        if not question or not answer:
            break
        included.append({"question": question, "answer": answer})
        remaining -= len(question) + len(answer)
    return list(reversed(included))


def chat_payload(prompt, data, *, stream, output_tokens):
    return {
        "model": CONFIG["model"],
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ],
        "stream": stream,
        "options": {
            "num_ctx": CONFIG["context_tokens"],
            "num_predict": output_tokens,
            "temperature": 0,
        },
    }


async def structured_request(client, url, payload, step):
    for attempt in range(2):
        try:
            with model_span(step, payload, version=CONFIG["version"]) as measurement:
                measurement.set_attribute("llm.attempt", attempt + 1)
                response = await client.post(
                    url + "/api/chat", json=payload,
                    timeout=httpx.Timeout(55, connect=5),
                )
                response.raise_for_status()
                result = response.json()
                model_metrics(measurement, result)
                return result["message"]["content"]
        except httpx.HTTPStatusError as error:
            if attempt or error.response.status_code not in (429, 500, 502, 503, 504):
                raise
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt:
                raise
        await asyncio.sleep(0.25)


async def choose_reads(client, url, conversation):
    payload = chat_payload(
        CONFIG["plan_prompt"], conversation, stream=False, output_tokens=CONFIG["planner_tokens"]
    )
    payload["format"] = ReadPlan.model_json_schema()
    plan = ReadPlan.model_validate_json(await structured_request(client, url, payload, "plan"))
    question = conversation["question"]
    if policy := policy_for(question):
        query = f"{POLICY_QUERIES[policy]}. {question}"[:250]
        return ReadPlan(account=asks_actual_plan(question), service=None, ticket_id=None, knowledge_query=query)
    if asks_actual_plan(question) and re.search(r"(?:какой|проверь|уточни)[^?!.]{0,35}тариф", question, re.I):
        return ReadPlan(account=True, service=None, ticket_id=None, knowledge_query=None)
    if plan.service and asks_only_for_status(question):
        plan = plan.model_copy(update={"knowledge_query": None})
    return plan


def proposal_action(question):
    if re.search(r"(измени|замени|поправь|исправь|обнови).{0,40}(черновик|текст|описание|тему)", question, re.I):
        return "revise"
    if re.fullmatch(r"\s*(да|подтверждаю|отправь|согласен|согласна)[.! ]*", question, re.I):
        return "confirm"
    if re.search(r"(подготовь|составь|создай|оформи|напиши).{0,40}(обращени|тикет|заявк)", question, re.I):
        if not re.search(r"не\s+(подготавливай|составляй|создавай|оформляй|пиши)", question, re.I):
            return "draft"
    return None


def ticket_description(question):
    description = question.partition(":")[2].strip() or question
    description = re.split(
        r"(?<=[.!?])\s+(?:обращение\s+)?пока\s+не\s+(?:отправляй|создавай)",
        description,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return description.strip()


async def prepare_proposal(client, url, identity, dialogue_id, question, action):
    previous = None
    if action in ("revise", "confirm"):
        previous = await run_in_threadpool(get_latest_proposal, dialogue_id, identity)
        if previous is None or previous["state"] != "pending":
            return None, "В этом диалоге нет черновика, ожидающего подтверждения."
    if action == "confirm":
        return None, "Подтверди отправку отдельно по идентификатору черновика."
    payload = chat_payload(
        CONFIG["draft_prompt"], {"request": question, "previous_draft": previous and previous["draft"]},
        stream=False, output_tokens=CONFIG["draft_tokens"],
    )
    payload["format"] = TicketDraft.model_json_schema()
    generated = TicketDraft.model_validate_json(await structured_request(client, url, payload, "draft"))
    draft = TicketDraft.model_validate({
        **generated.model_dump(),
        "description": ticket_description(question),
    })
    proposal = await run_in_threadpool(
        save_proposal, dialogue_id, identity, draft, replaces=previous and previous["proposal_id"]
    )
    text = (
        f"Черновик обращения: {draft.subject}\n{draft.description}\n"
        f"Приоритет: {draft.priority}. Подтверди отправку отдельно."
    )
    return proposal, text


def proposal_event(proposal):
    return event(
        "proposal", proposal_id=str(proposal["proposal_id"]), draft=proposal["draft"],
        state=proposal["state"],
    )


def asks_only_for_status(question):
    current_status = re.search(r"сбо[йяе]|авари|работает|недоступ|статус", question, re.IGNORECASE)
    asks_for_rules = re.search(
        r"\bкак\b|что делать|почему|лимит|правил|документац|инструкц|размер|причин",
        question,
        re.IGNORECASE,
    )
    return bool(current_status and not asks_for_rules)


async def read_sources(client, token, identity, plan):
    evidence = {}
    used = []
    if plan.account or plan.service:
        account = Account.model_validate(await domain_get(client, "/account", token))
        if account.tenant_id != identity.tenant_id:
            raise ValueError("Account does not match authenticated identity")
        evidence["account"] = account.model_dump(exclude={"tenant_id"})
        used.append("get_account")
    if plan.service:
        status = ServiceStatus.model_validate(
            await domain_get(client, f"/services/{plan.service}", token)
        )
        if status.service_id != plan.service or status.region != account.region:
            raise ValueError("Unexpected service status")
        evidence["service"] = status.model_dump()
        used.append("get_service_status")
    if plan.ticket_id:
        try:
            ticket = Ticket.model_validate(await domain_get(client, f"/tickets/{plan.ticket_id}", token))
        except httpx.HTTPStatusError as error:
            if error.response.status_code not in (403, 404):
                raise
            evidence["ticket"] = {"denied": True}
        else:
            if ticket.ticket_id != plan.ticket_id:
                raise ValueError("Unexpected ticket identifier")
            evidence["ticket"] = ticket.model_dump()
        used.append("get_ticket")
    if plan.knowledge_query:
        with span("search_knowledge") as retrieval:
            found = await run_in_threadpool(search, plan.knowledge_query, identity)
            candidates = [
                {"id": f"{doc.document_id}@{doc.version}", "score": doc.score,
                 "chunk_id": doc.chunk_id, "scope": doc.scope}
                for doc in found.sources
            ]
            rejected = [hit.model_dump() for hit in found.excluded]
            retrieval.set_attribute("retrieval.index", found.index_version)
            retrieval.set_attribute("retrieval.filters", "current, public, reviewed source")
            retrieval.set_attribute("retrieval.candidates", json.dumps(candidates, ensure_ascii=False))
            retrieval.set_attribute("retrieval.excluded", json.dumps(rejected, ensure_ascii=False))
            usage = current_usage.get()
            if usage is not None:
                usage["candidates"] = candidates
                usage["excluded"] = rejected
        evidence["documents"] = [
            {"id": f"{doc.document_id}@{doc.version}", "title": doc.title, "text": doc.content}
            for doc in found.sources[:CONFIG["source_limit"]]
        ]
        used.append("search_knowledge")
    return evidence, used


def read_answer(evidence, question):
    if policy := policy_for(question):
        return policy_answer(policy, question, evidence.get("documents", []), evidence.get("account"))
    if "documents" in evidence:
        return None
    parts = []
    if service := evidence.get("service"):
        names = {"upload": "Загрузка файлов", "auth": "Вход", "search": "Поиск"}
        statuses = {"operational": "штатная работа", "degraded": "работает с перебоями", "outage": "недоступен"}
        name = names[service["service_id"]]
        status = statuses[service["status"]]
        parts.append(f"{name}, регион {service['region']}: {status}.")
        if service["incident_id"]:
            parts.append(f"Инцидент {service['incident_id']}.")
    elif account := evidence.get("account"):
        parts.append(f"Текущий тариф — {account['plan']}, регион — {account['region']}.")
        parts.append(
            f"Использовано {account['storage_used_gib']} из {account['storage_limit_gib']} ГиБ."
        )
    if ticket := evidence.get("ticket"):
        if ticket.get("denied"):
            parts.append("Это обращение недоступно.")
        else:
            parts.append(f"Обращение {ticket['ticket_id']}: {ticket['subject']}. Статус — {ticket['status']}.")
    return " ".join(parts) if parts else None


def asks_to_recall(question):
    if re.search(r"актуальн|текущ|действующ|сейчас|проверь|фактическ", question, re.IGNORECASE):
        return False
    return bool(re.search(
        r"помнишь|вспомни|запомнил|сохранил|(?:просил|просила)\s+.{0,24}(?:использовать|запомнить|инструкц)",
        question,
        re.IGNORECASE,
    ))


async def relevant_memory(question, identity):
    return await run_in_threadpool(
        lambda: recall(
            question, identity, limit=CONFIG["memory_limit"], min_score=CONFIG["memory_min_score"]
        )
    )


async def answer_text(client, url, conversation, evidence, direct):
    if direct is not None:
        yield direct
        return
    if "documents" in evidence:
        passages = relevant_passages(conversation["question"], evidence["documents"])
        if passages:
            payload = chat_payload(
                CONFIG["source_prompt"], {"question": conversation["question"],
                "passages": [text for _, text in passages]}, stream=False, output_tokens=32,
            )
            payload["format"] = PassageChoice.model_json_schema()
            choice = PassageChoice.model_validate_json(
                await structured_request(client, url, payload, "select_passage")
            ).passage
            if choice is not None and choice < len(passages):
                source, text = passages[choice]
                yield f"{text} [{source}]"
                return
        yield NO_EVIDENCE
        return
    payload = chat_payload(
        CONFIG["answer_prompt"], {**conversation, "evidence": evidence},
        stream=True, output_tokens=CONFIG["answer_tokens"],
    )
    with model_span("answer", payload, version=CONFIG["version"]) as measurement:
        started = monotonic()
        first = True
        async with aclosing(stream_chat(client, url, payload, CONFIG["request_timeout"])) as chunks:
            async for chunk in chunks:
                if first:
                    measurement.set_attribute("llm.first_chunk_ms", elapsed(started))
                    first = False
                if chunk.get("done"):
                    model_metrics(measurement, chunk)
                content = chunk.get("message", {}).get("content", "")
                if not isinstance(content, str):
                    raise ValueError("Invalid model text")
                if content:
                    yield content


async def stream_turn(client, url, identity, token, request_id, question, history, started, *, dialogue_id):
    state = "failed"
    terminal = None
    fragments = []
    first_text = None
    used_memory = False
    run_span = trace.get_current_span()
    usage = current_usage.get() or {}
    try:
        context = run_span.get_span_context()
        yield event("start", request_id=str(request_id), config=CONFIG["version"],
                    trace_id=f"{context.trace_id:032x}" if context.is_valid else None)
        async with asyncio.timeout(CONFIG["request_timeout"]):
            with span("history", loaded_turns=len(history)):
                conversation = {"history": trim_history(history), "question": question}
            action = proposal_action(question)
            recall_request = action is None and asks_to_recall(question)
            if action:
                proposal, direct = await prepare_proposal(client, url, identity, dialogue_id, question, action)
                if proposal:
                    yield proposal_event(proposal)
                evidence, used = {}, []
            elif recall_request:
                evidence, used, direct = {}, [], None
            else:
                note = NOTE_CODE.search(question)
                if note:
                    plan = ReadPlan(account=False, service=None, ticket_id=None, knowledge_query=note[0])
                else:
                    plan = await choose_reads(client, url, conversation)
                    ticket = re.search(r"\bT[0-9]{1,12}\b", question, re.IGNORECASE)
                    if ticket and not plan.ticket_id:
                        plan = plan.model_copy(update={"ticket_id": ticket[0].upper()})
                evidence, used = await read_sources(client, token, identity, plan)
                direct = read_answer(evidence, question)
                if note:
                    evidence.pop("documents", None)
                    direct = "У меня нет проверенного источника для ответа по этой заметке."
                elif evidence.get("ticket", {}).get("denied"):
                    direct = "Это обращение недоступно."
            with span("memory") as memory_span:
                facts = await relevant_memory(question, identity) if direct is None else []
                memory_span.set_attribute("matches", len(facts))
            used_memory = bool(facts)
            if recall_request:
                direct = (
                    f"В памяти сохранено: {facts[0]['value']}"
                    if facts else "Подходящей сохранённой заметки не нашлось."
                )
            elif facts:
                conversation["memory"] = [
                    {"key": fact["memory_key"], "value": fact["value"]} for fact in facts
                ]
            yield event("tools", names=used)
            yield event("memory", facts=[
                {"id": str(fact["fact_id"]), "version": fact["version"]} for fact in facts
            ])
            yield event("sources", sources=[
                {"id": doc["id"], "title": doc["title"]} for doc in evidence.get("documents", [])
            ])
            run_span.set_attribute("context.tools", used)
            run_span.set_attribute("context.history_turns", len(conversation["history"]))
            run_span.set_attribute("context.source_ids", [doc["id"] for doc in evidence.get("documents", [])])
            read_results = {
                name: {key: fields[key] for key in keys if key in fields}
                for name, keys in (
                    ("account", ("plan", "region", "storage_used_gib", "storage_limit_gib")),
                    ("service", ("service_id", "region", "status", "incident_id")),
                    ("ticket", ("ticket_id", "status", "denied")),
                )
                if (fields := evidence.get(name))
            }
            run_span.set_attribute("tools.results", json.dumps(read_results, ensure_ascii=False))
            # Test artifacts carry the fictional questions. Traces keep IDs and public source excerpts.
            public_sources = [
                doc for doc in evidence.get("documents", [])
                if doc["id"] in {item["id"] for item in usage.get("candidates", []) if item["scope"] == "public"}
            ]
            run_span.set_attribute("context.public_excerpts", json.dumps(public_sources, ensure_ascii=False))
            async with aclosing(
                answer_text(client, url, conversation, evidence, direct)
            ) as messages:
                async for content in messages:
                    fragments.append(content)
                    if first_text is None and content.strip():
                        first_text = round((monotonic() - started) * 1000)
                    yield event("text", text=content)
            if first_text is None:
                raise ValueError("Model returned no answer")
            state = "completed"
            terminal = event("done", ttft_ms=first_text, duration_ms=elapsed(started), **usage)
    except (asyncio.CancelledError, GeneratorExit):
        state = "cancelled"
        raise
    except (TimeoutError, httpx.TimeoutException):
        terminal = event("error", code="timeout", message="Запрос занял слишком много времени.")
    except ProposalConflict:
        terminal = event("error", code="proposal_conflict", message="Черновик изменился. Проверь новую версию.")
    except (HTTPException, httpx.HTTPError, psycopg.Error, OSError, RuntimeError, KeyError, AttributeError, ValueError):
        terminal = event("error", code="unavailable", message="Не удалось завершить ответ.")
    finally:
        run_span.set_attribute("request.state", state)
        if first_text is not None:
            run_span.set_attribute("request.ttft_ms", first_text)
        run_span.set_attribute("request.duration_ms", elapsed(started))
        with anyio.CancelScope(shield=True):
            try:
                with span("persist", state=state):
                    saved = await run_in_threadpool(
                        finish_turn, request_id, state, "".join(fragments), used_memory=used_memory
                    )
            except psycopg.Error:
                saved = False
                logger.exception("Could not finish turn %s", request_id)
            if not saved:
                terminal = event("error", code="history_unavailable", message="Не удалось сохранить ответ.")
    if terminal:
        yield terminal
