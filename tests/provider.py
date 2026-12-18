import asyncio
import json
from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse


app = FastAPI()

script = []
observed = []


@app.post("/script")
def configure(steps: list[dict]):
    script[:] = steps
    observed.clear()

    return {"ok": True}


@app.get("/observed")
def seen():
    return observed


@app.get("/v1/models")
def models():
    return {"data": [{"id": "contract-simulator"}]}


@app.post("/v1/chat/completions")
async def chat(body: dict):
    observed.append(body)

    if not script:
        return Response(status_code=400)

    step = script.pop(0)

    if step.get("delay"):
        await asyncio.sleep(step["delay"])

    if "status" in step:
        return Response(status_code=step["status"])

    usage = {
        "prompt_tokens": 70,
        "completion_tokens": 12,
    }

    if not body["stream"]:
        calls = []

        for i, (name, args) in enumerate(step.get("calls", [])):
            calls.append({
                "id": "call" + str(i),
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            })

        reason = "stop"
        if calls:
            reason = "tool_calls"

        return {
            "choices": [
                {
                    "finish_reason": reason,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": calls,
                    },
                }
            ],
            "usage": usage,
        }

    async def frames():
        for chunk in step.get("chunks", ["ответ", " завершен"]):
            data = {
                "choices": [
                    {
                        "delta": {"content": chunk},
                        "finish_reason": None,
                    }
                ]
            }

            yield "data: " + json.dumps(data) + "\n\n"
            await asyncio.sleep(step.get("pause", 0.01))

        if not step.get("drop"):
            data = {
                "choices": [
                    {
                        "delta": {},
                        "finish_reason": step.get("finish_reason", "stop"),
                    }
                ]
            }
            yield "data: " + json.dumps(data) + "\n\n"

            data = {
                "choices": [],
                "usage": usage,
            }
            yield "data: " + json.dumps(data) + "\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        frames(),
        media_type="text/event-stream",
    )
