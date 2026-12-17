import argparse
import json
import os
from getpass import getpass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def create_dialogue(url, token):
    request = Request(
        f"{url.rstrip('/')}/dialogues",
        method="POST",
        headers={"Authorization": f"Bearer {token}"},
    )
    with urlopen(request, timeout=10) as response:
        return json.load(response)["dialogue_id"]


def ask(question, url, token, dialogue_id=None, key=None):
    path = f"/dialogues/{dialogue_id}/messages" if dialogue_id else "/support/upload-limit"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
    if key:
        headers["Idempotency-Key"] = key
    request = Request(
        f"{url.rstrip('/')}{path}",
        data=json.dumps({"query": question}).encode("utf-8"),
        headers=headers,
    )
    name = None
    sources = []
    with urlopen(request, timeout=130) as response:
        for line in response:
            line = line.decode("utf-8").rstrip("\r\n")
            if line.startswith("event: "):
                name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data = json.loads(line.removeprefix("data: "))
                if name == "sources":
                    sources = [source["id"] for source in data["sources"]]
                elif name == "proposal":
                    print(f"Черновик: {data['proposal_id']}")
                elif name == "text":
                    print(data["text"], end="", flush=True)
                elif name == "done":
                    print()
                    if sources:
                        print("Документы для ответа:", ", ".join(sources))
                    return
                elif name == "error":
                    raise RuntimeError(data["message"])
    raise RuntimeError("Поток оборвался до завершения ответа.")


def confirm(url, token, dialogue_id, proposal_id, key):
    path = f"/dialogues/{dialogue_id}/proposals/{proposal_id}/confirm"
    request = Request(
        f"{url.rstrip('/')}{path}",
        method="POST",
        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key},
    )
    with urlopen(request, timeout=20) as response:
        print("Обращение:", json.load(response)["ticket_id"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?")
    parser.add_argument("--url", default="http://localhost:8000")
    dialogue = parser.add_mutually_exclusive_group()
    dialogue.add_argument("--new-dialogue", action="store_true")
    dialogue.add_argument("--dialogue", help="Идентификатор существующего диалога")
    parser.add_argument("--confirm-proposal", help="Идентификатор черновика, который нужно отправить")
    parser.add_argument("--key", help="Ключ запроса для безопасного повтора")
    args = parser.parse_args()
    if args.confirm_proposal:
        if not args.dialogue or not args.key or args.question:
            parser.error("Для подтверждения укажите --dialogue и --key без текста вопроса.")
    elif not args.question:
        parser.error("Для сообщения укажите текст вопроса.")
    elif args.key and not (args.dialogue or args.new_dialogue):
        parser.error("Ключ сообщения используется только в диалоге.")
    token = os.getenv("NIMBUS_TOKEN") or getpass("Токен NimbusDesk: ")
    try:
        if args.confirm_proposal:
            confirm(args.url, token, args.dialogue, args.confirm_proposal, args.key)
            return
        dialogue_id = args.dialogue
        if args.new_dialogue:
            dialogue_id = create_dialogue(args.url, token)
            print(f"Диалог: {dialogue_id}")
        ask(args.question, args.url, token, dialogue_id, args.key)
    except HTTPError as error:
        detail = json.load(error).get("detail", error.reason)
        parser.exit(1, f"\nОшибка HTTP {error.code}: {detail}\n")
    except (URLError, RuntimeError, TimeoutError) as error:
        parser.exit(1, f"\n{error}\n")


if __name__ == "__main__":
    main()
