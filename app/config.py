import os
import tomllib
from pathlib import Path
from types import SimpleNamespace
from app.db import digest


def config(name=None):
    name = name or os.getenv("CONFIG", "baseline")

    if name not in ("baseline", "candidate"):
        raise ValueError("config must be baseline or candidate")

    values = {}

    for file in ("base", name):
        values.update(tomllib.loads(Path(f"configs/{file}.toml").read_text()))

    version = name + "-" + digest(values)[:12]

    return SimpleNamespace(**values, name=name, version=version)


cfg = config()
prompt = Path(cfg.prompt).read_text()
prompt_version = digest(prompt)[:16]
