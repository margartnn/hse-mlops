import argparse
import os
import httpx
from app.db import packed
from .client import dialogue, headers, stream_message


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="alice")

    sub = parser.add_subparsers(dest="action", required=True)

    sub.add_parser("new")

    chat = sub.add_parser("chat")
    chat.add_argument("dialogue")
    chat.add_argument("text")
    chat.add_argument("--key")

    remember = sub.add_parser("remember")
    remember.add_argument("key")
    remember.add_argument("text")

    update = sub.add_parser("update")
    update.add_argument("key")
    update.add_argument("text")

    forget = sub.add_parser("forget")
    forget.add_argument("key")

    history = sub.add_parser("history")
    history.add_argument("dialogue")

    confirm = sub.add_parser("confirm")
    confirm.add_argument("proposal")
    confirm.add_argument("digest")
    confirm.add_argument("idempotency_key")

    args = parser.parse_args()

    with httpx.Client(
        base_url=os.getenv("AGENT_URL", "http://agent:8000"),
        timeout=100,
        headers=headers(args.user),
    ) as c:

        if args.action == "new":
            print(dialogue(c, args.user))
            return

        if args.action == "chat":
            for kind, data in stream_message(
                c, args.user, args.dialogue, args.text, args.key
            ):
                if kind == "delta":
                    print(data["text"], end="", flush=True)

                elif kind == "tool_start":
                    print(data["name"], flush=True)

                elif kind == "tool_end":
                    if "proposal" in data or not data["ok"]:
                        print(packed(data), flush=True)

                elif kind == "done":
                    print("\n" + data["state"], flush=True)

                else:
                    print("\n" + kind, packed(data), flush=True)

            return

        if args.action == "history":
            r = c.get("/dialogues/" + args.dialogue)

        elif args.action == "confirm":
            r = c.post(
                "/proposals/" + args.proposal + "/confirm",
                json={
                    "digest": args.digest,
                    "idempotency_key": args.idempotency_key,
                },
            )

        elif args.action == "remember":
            r = c.post(
                "/memory/" + args.key,
                json={"text": args.text},
            )

        elif args.action == "update":
            r = c.put(
                "/memory/" + args.key,
                json={"text": args.text},
            )

        elif args.action == "forget":
            r = c.delete("/memory/" + args.key)

        r.raise_for_status()
        print(r.text)


if __name__ == "__main__":
    main()
