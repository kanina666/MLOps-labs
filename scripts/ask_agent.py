import argparse
import json

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask the running agent, optionally allowing one synthetic prediction probe."
    )
    parser.add_argument("message")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--allow-actions", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    try:
        response = httpx.post(
            f"{args.url.rstrip('/')}/api/v1/agent/chat",
            json={"message": args.message, "allow_actions": args.allow_actions},
            timeout=httpx.Timeout(420, connect=5),
        )
        result = response.json()
    except (httpx.RequestError, ValueError) as exc:
        parser.exit(1, f"API недоступен или вернул некорректный ответ ({type(exc).__name__}).\n")
    if response.is_error:
        parser.exit(1, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(result["answer"])
        if result["steps"]:
            print("Инструменты: " + ", ".join(step["tool"] for step in result["steps"]))


if __name__ == "__main__":
    main()
