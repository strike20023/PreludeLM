"""Append completed text, speech or image events, then ask one question."""

import argparse
import base64
from pathlib import Path

import httpx
from openai import OpenAI

MODEL = "Qwen4-35B-A3B"


def content(path):
    ext = path.suffix.lower()
    if ext == ".txt":
        return path.read_text(encoding="utf-8")
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    if ext in (".jpg", ".jpeg"):
        return [
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + data},
            }
        ]
    if ext in (".wav", ".mp3"):
        return [
            {"type": "input_audio", "input_audio": {"format": ext[1:], "data": data}}
        ]
    raise ValueError("Use .txt, .jpg, .jpeg, .wav or .mp3")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "inputs", type=Path, nargs="*", help="Ordered files, one event each"
    )
    cli.add_argument(
        "--question", default="Summarize what you received in one sentence."
    )
    cli.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    args = cli.parse_args()
    events = (
        (content(p) for p in args.inputs)
        if args.inputs
        else ["The red box code is 8294.", "The blue box code is 6317."]
    )
    with httpx.Client(base_url=args.base_url, timeout=180, trust_env=False) as http:
        client = OpenAI(
            api_key="local", base_url=args.base_url, max_retries=0, http_client=http
        )
        key = None
        try:
            for event in events:
                data = {
                    "model": MODEL,
                    "messages": [{"role": "user", "content": event}],
                }
                if key:
                    data["prefill_id"] = key
                r = http.post("pre-prefill", json=data)
                if r.is_error:
                    raise RuntimeError(r.text)
                receipt = r.json()
                key = receipt["prefill_id"]
                print(
                    "Committed",
                    receipt["prefilled_tokens"],
                    "tokens, reused",
                    receipt["cached_tokens"],
                )
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": args.question}],
                extra_body={"prefill_id": key},
                stream=True,
            )
            key = None
            for chunk in response:
                if chunk.choices:
                    print(chunk.choices[0].delta.content or "", end="", flush=True)
            print()
        finally:
            if key:
                http.delete("pre-prefill/" + key)


if __name__ == "__main__":
    main()
