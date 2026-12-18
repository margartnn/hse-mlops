import httpx
import time
import json

def main():
    for _ in range(30):
        try:
            r = httpx.get("http://agent:8000/health", timeout=10)
            r.raise_for_status()
        except httpx.HTTPError:
            time.sleep(0.3)
            continue

        result = r.json()
        print(json.dumps(result, ensure_ascii=False, indent=2))

        for name in ("pgvector", "support", "encoder", "jaeger"):
            if not result.get(name):
                raise SystemExit(f"{name} unavailable")
        return
    raise SystemExit("agent unavailable")

if __name__ == "__main__":
    main()
