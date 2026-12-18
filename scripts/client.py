import json
import os
from uuid import uuid4

def headers(user):
    tokens = json.loads(os.environ["AUTH_TOKENS"])

    for token, u in tokens.items():
        if u["user_id"] == user:
            return {"Authorization": "Bearer " + token}

    raise ValueError("Unknown user")


def parse(lines):
    name = None

    for line in lines:
        if line.startswith("event: "):
            name = line[7:]

        if line.startswith("data: "):
            yield name, json.loads(line[6:])


def dialogue(client, user):
    r = client.post("/dialogues", headers=headers(user))
    r.raise_for_status()

    return r.json()["dialogue_id"]


def stream_message(client, user, did, text, key=None):
    name = None

    with client.stream(
        "POST",
        f"/dialogues/{did}/messages",
        headers=headers(user),
        json={"text": text, "idempotency_key": key or uuid4().hex},
    ) as r:
        r.raise_for_status()

        for name, data in parse(r.iter_lines()):
            yield name, data

    if name != "done":
        raise RuntimeError("unterminated SSE")


def message(client, user, did, text, key=None):
    events = list(stream_message(client, user, did, text, key))
    request_id = events[-1][1]["request_id"]

    req = client.get(
        "/requests/" + request_id,
        headers=headers(user),
    )
    req.raise_for_status()

    return req.json(), events


def confirm(client, user, proposal, key):
    return client.post(
        "/proposals/" + proposal["proposal_id"] + "/confirm",
        headers=headers(user),
        json={
            "digest": proposal["digest"],
            "idempotency_key": key,
        },
    )
