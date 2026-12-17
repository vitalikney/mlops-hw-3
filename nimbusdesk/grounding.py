import re

from nimbusdesk.support import NUMBER, UNIT, context_for_model, format_facts

NO_EVIDENCE = "Не нашёл в документации сведений, на которых можно уверенно ответить."
POLICY_QUERIES = {
    "upload_limits": "максимальный размер одного загружаемого файла лимит тарифа",
    "deleted_retention": "восстановление удалённых файлов срок хранения корзины",
    "version_history": "история файла количество последних версий",
}


def policy_for(question):
    text = question.casefold()
    if "корзин" in text or ("удал" in text and ("восстанов" in text or "дней" in text)):
        return "deleted_retention"
    if re.search(r"истори|верси", text) and re.search(r"файл|хран|сохраня", text):
        return "version_history"
    if "файл" in text and (
        re.search(r"размер|лимит|максим|больш", text)
        or re.search(rf"{NUMBER}\s*{UNIT}\b", text, re.IGNORECASE)
    ):
        return "upload_limits"
    return None


def asks_actual_plan(question):
    return bool(
        re.search(r"тариф|подписк|план", question, re.IGNORECASE)
        and re.search(r"у нас|наш|фактическ|текущ|действующ|моей", question, re.IGNORECASE)
    )


def mentioned_plan(question, document):
    available = set(re.findall(r"\b([A-Za-z][A-Za-z0-9_-]*)\s*[:—–-]\s*\d", document))
    mentioned = [plan for plan in available if re.search(rf"\b{re.escape(plan)}\b", question, re.IGNORECASE)]
    return mentioned[0] if len(mentioned) == 1 else None


def policy_answer(policy, question, documents, account=None):
    matching = False
    for doc in documents:
        identifier, version = doc["id"].rsplit("@", 1)
        if identifier != policy:
            continue
        matching = True
        plan = account["plan"] if account else mentioned_plan(question, doc["text"])
        if not plan:
            continue
        if policy == "upload_limits":
            source = {"document_id": identifier, "version": version, "content": doc["text"]}
            facts = context_for_model(plan, [source], question)
            if "limit_mib" in facts:
                return format_facts(facts, actual_plan=account is not None)
        else:
            answer = tariff_count(policy, plan, doc, question)
            if answer:
                return answer
    if not matching or account or asks_actual_plan(question):
        return NO_EVIDENCE
    return "Уточни, пожалуйста, о каком тарифе речь."


def tariff_count(policy, plan, doc, question):
    unit = r"(?:\s+(?:дней|дня|день))" if policy == "deleted_retention" else ""
    match = re.search(
        rf"\b{re.escape(plan)}\s*[:—–-]\s*(\d+)\b{unit}", doc["text"], re.IGNORECASE
    )
    if not match:
        return None
    maximum = int(match[1])
    citation = f"[{doc['id']}]"
    if policy == "version_history":
        return f"На тарифе {plan} история хранит до {maximum} версий одного файла. Это количество версий {citation}."
    answer = f"На тарифе {plan} корзина хранит файлы {maximum} дн. {citation}."
    periods = re.findall(r"\b(\d+)\s+(?:дней|дня|день)\b", question, re.IGNORECASE)
    if len(periods) == 1:
        elapsed = int(periods[0])
        if elapsed < maximum:
            answer += " Указанный срок ещё не истёк."
        elif elapsed > maximum:
            answer += " Указанный срок уже истёк."
        else:
            answer += " Срок на границе. Для проверки нужно точное время удаления."
    if re.search(r"ручная окончательная очистка", doc["text"], re.IGNORECASE):
        answer += " После ручной окончательной очистки восстановление недоступно."
    return answer


def terms(text):
    words = re.findall(r"[а-яёa-z]{4,}", text.casefold())
    ignored = {"како", "каки", "кака", "можн", "долж", "нужн", "пожа", "nimb", "чере", "если", "кото", "подс"}
    return {word[:4] for word in words if word[:4] not in ignored}


def relevant_passages(question, documents):
    query_terms = terms(question)
    passages = []
    for doc in documents:
        for sentence in re.split(r"(?<=[.!?])\s+", doc["text"]):
            if len(query_terms & terms(sentence)) >= 2:
                passages.append((doc["id"], sentence))
    return passages[:12]
