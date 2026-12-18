import argparse
import json
import secrets
from pathlib import Path
from urllib.request import urlopen
import shutil
import hashlib


REV = "2c4055b12046f11709e9df2c122e59ffbdc2f900"
MODEL = "Xenova/paraphrase-multilingual-MiniLM-L12-v2"

FILES = {
    "onnx/model_quantized.onnx": "66fc00f5f29afcaff34092e1bdd20008ca3918265a82fb9695a551e510cc4ebc",
    "tokenizer.json": "b60b6b43406a48bf3638526314f3d232d97058bc93472ff2de930d43686fa441",
}


def init():
    env = Path(".env")

    if env.exists():
        content = env.read_text()
    else:
        content = Path(".env.example").read_text()

    lines = content.splitlines()

    for i, line in enumerate(lines):
        if line == "AUTH_TOKENS=":
            users = json.loads(
                Path("data/service_state.json").read_text()
            )["identities"]

            tokens = {}

            for user in users:
                token = secrets.token_urlsafe(32)
                tokens[token] = user

            lines[i] += "'" + json.dumps(tokens, separators=(",", ":")) + "'"

        elif line == "POSTGRES_PASSWORD=":
            lines[i] += secrets.token_hex(24)

    env.touch(mode=0o600)
    env.write_text("\n".join(lines) + "\n")


def weights():
    directory = Path(".cache/model")
    directory.mkdir(parents=True, exist_ok=True)

    for remote, checksum in FILES.items():
        dest = directory / Path(remote).name

        if dest.exists():
            continue

        url = f"https://huggingface.co/{MODEL}/resolve/{REV}/{remote}"
        tmp = dest.with_suffix(".part")

        with urlopen(url, timeout=90) as response:
            with tmp.open("wb") as out:
                shutil.copyfileobj(response, out)

        with tmp.open("rb") as f:
            actual_checksum = hashlib.file_digest(f, "sha256").hexdigest()

        if actual_checksum != checksum:
            raise ValueError(f"Incorrect SHA-256 for {remote}")

        tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["init", "weights"])
    args = parser.parse_args()

    if args.action == "init":
        init()
    else:
        weights()
