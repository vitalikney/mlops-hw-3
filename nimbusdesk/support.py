import asyncio
import json
import os
import re
import tomllib
from contextlib import aclosing
from decimal import Decimal
from pathlib import Path
from time import monotonic
from uuid import uuid4

import httpx
import psycopg
from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool
from nimbusdesk.telemetry import model_metrics, model_span, span

with Path(__file__).with_name("support.toml").open("rb") as file:
    CONFIG = tomllib.load(file)

NUMBER = r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?"
UNIT = r"(МиБ|ГиБ|MiB|GiB)"


def make_client():
    return httpx.AsyncClient(timeout=httpx.Timeout(5, read=40), trust_env=False)


async def domain_get(client, path, token):
    operation = path.split("/", 2)[1]
    with span(f"domain.{operation}") as call:
        response = await client.get(
            os.environ["DOMAIN_URL"] + path,
            headers={"Authorization": f"Bearer {token}"},
            timeout=2,
        )
        call.set_attribute("http.status_code", response.status_code)
        if response.status_code == 401:
            raise HTTPException(401, "Invalid credentials", headers={"WWW-Authenticate": "Bearer"})
        response.raise_for_status()
        return response.json()


def event(name, **payload):
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def context_for_model(plan, sources, question):
    plan_limit = re.compile(
        rf"\b{re.escape(plan)}\s*[:—–-]\s*({NUMBER})\s*{UNIT}\b",
        re.IGNORECASE,
    )
    sizes = re.findall(rf"(?<![\d.,-])({NUMBER})\s*{UNIT}\b", question, re.IGNORECASE)
    context = {"account": {"plan": plan}, "documents": []}
    for source in sources:
        if source["document_id"] != "upload_limits":
            continue
        limit = plan_limit.search(source["content"])
        if limit is None:
            continue
        limit_mib = to_mib(*limit.groups())
        context["documents"].append({
            "id": f"{source['document_id']}@{source['version']}",
            "text": limit.group(),
        })
        context["limit_mib"] = str(limit_mib)
        if len(sizes) == 1:
            size_mib = to_mib(*sizes[0])
            context["file_size_mib"] = str(size_mib)
            context["fits"] = size_mib <= limit_mib
        break
    return context


def to_mib(value, unit):
    amount = Decimal("".join(value.split()).replace(",", "."))
    return amount * 1024 if unit.casefold() in {"гиб", "gib"} else amount


def format_facts(context, *, actual_plan=True):
    plan = context["account"]["plan"]
    limit = context.get("limit_mib")
    if limit is None:
        return f"Текущий тариф — {plan}. В документации не нашлось лимита для этого тарифа."
    source = context["documents"][0]["id"]
    if actual_plan:
        text = f"Текущий тариф — {plan}. Лимит одного файла — {limit} МиБ [{source}]."
    else:
        text = f"На тарифе {plan} лимит одного файла — {limit} МиБ [{source}]."
    if "fits" in context:
        relation = "укладывается в лимит" if context["fits"] else "превышает лимит"
        text += f" Файл размером {context['file_size_mib']} МиБ {relation}."
    return text


def advice_instruction(context):
    if context.get("fits") is False:
        return "Предложи пользователю уменьшить размер файла."
    if context.get("fits") is True:
        return "Предложи проверить свободное место, если загрузка всё равно не идёт."
    if "limit_mib" in context:
        return "Попроси пользователя указать размер файла в МиБ или ГиБ."
    return "Предложи уточнить лимит файла в поддержке."


async def model_chunks(client, url, context):
    payload = {
        "model": CONFIG["model"],
        "messages": [
            {"role": "system", "content": CONFIG["prompt"]},
            {"role": "user", "content": advice_instruction(context)},
        ],
        "stream": True,
        "options": {
            "num_ctx": CONFIG["context_tokens"],
            "num_predict": CONFIG["output_tokens"],
            "temperature": CONFIG["temperature"],
        },
    }
    with model_span("upload_advice", payload, version=CONFIG["version"]) as measurement:
        async for chunk in stream_chat(client, url, payload, CONFIG["request_timeout"]):
            if chunk.get("done"):
                model_metrics(measurement, chunk)
            yield chunk


async def stream_chat(client, url, payload, seconds):
    timeout = httpx.Timeout(seconds, connect=5)
    async with client.stream("POST", url + "/api/chat", json=payload, timeout=timeout) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.strip():
                continue
            chunk = json.loads(line)
            if not isinstance(chunk, dict) or "error" in chunk:
                raise ValueError("Invalid model response")
            yield chunk
            if chunk.get("done") is True:
                return
    raise ValueError("Model stream ended without completion")


async def upload_answer(client, url, identity, token, question, search, started):
    request_id = str(uuid4())
    yield event("start", request_id=request_id, config=CONFIG["version"])
    first_model_text = None
    try:
        async with asyncio.timeout(CONFIG["request_timeout"]):
            account = await domain_get(client, "/account", token)
            if account["tenant_id"] != identity.tenant_id or not isinstance(account["plan"], str):
                raise ValueError("Account does not match authenticated identity")
            lookup = f"Максимальный размер одного загружаемого файла на тарифе {account['plan']}"
            result = await run_in_threadpool(search, lookup, identity)
            sources = result.sources[:CONFIG["source_limit"]]
            context = context_for_model(account["plan"], [row.model_dump() for row in sources], question)
            source_titles = {f"{row.document_id}@{row.version}": row.title for row in sources}
            yield event("sources", index_version=result.index_version, sources=[
                {"id": doc["id"], "title": source_titles[doc["id"]]}
                for doc in context["documents"]
            ])
            first_text = round((monotonic() - started) * 1000)
            yield event("text", text=format_facts(context) + "\n\n")
            model_started = monotonic()
            async with aclosing(model_chunks(client, url, context)) as chunks:
                async for chunk in chunks:
                    message = chunk.get("message", {})
                    if not isinstance(message, dict):
                        raise ValueError("Invalid model message")
                    content = message.get("content", "")
                    if not isinstance(content, str):
                        raise ValueError("Invalid model text")
                    if content:
                        if first_model_text is None and content.strip():
                            first_model_text = round((monotonic() - model_started) * 1000)
                        yield event("text", text=content)
            if first_model_text is None:
                raise ValueError("Model returned no answer")
    except (TimeoutError, httpx.TimeoutException):
        yield event("error", code="timeout", message="Запрос занял слишком много времени.")
    except httpx.HTTPStatusError as error:
        code = "overloaded" if error.response.status_code == 429 else "unavailable"
        yield event("error", code=code, message="Сервис сейчас недоступен.")
    except (HTTPException, httpx.RequestError, psycopg.Error, OSError, RuntimeError, KeyError, ValueError):
        yield event("error", code="unavailable", message="Не удалось завершить ответ.")
    else:
        yield event(
            "done",
            ttft_ms=first_text,
            model_ttft_ms=first_model_text,
            duration_ms=round((monotonic() - started) * 1000),
            input_tokens=chunk.get("prompt_eval_count"),
            output_tokens=chunk.get("eval_count"),
        )
