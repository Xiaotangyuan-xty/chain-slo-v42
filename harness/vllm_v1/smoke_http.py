"""Send a small natural-generation workflow to an already-running V1 server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4


def _generate(url, model, prompt, metadata, cap):
    payload = dict(
        model=model, prompt=prompt, max_tokens=cap, temperature=0.0,
        vllm_xargs={"ours1": json.dumps(metadata, separators=(",", ":"))},
    )
    request = Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    if not result.get("choices") or not result["choices"][0].get("finish_reason"):
        raise RuntimeError("vLLM did not return a terminal completion")
    return result["choices"][0]["text"], result["usage"]["completion_tokens"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True, help="served model name")
    args = ap.parse_args()
    normalized = urlsplit(args.url)
    if (normalized.scheme != "http" or normalized.hostname not in ("127.0.0.1", "localhost", "::1")
            or normalized.username or normalized.password or normalized.path not in ("", "/")
            or normalized.query or normalized.fragment):
        ap.error("--url must be an HTTP loopback server origin")
    url = args.url.rstrip("/") + "/v1/completions"
    widths = (1, 3, 1)
    caps = (16, 16, 16)
    metadata = dict(
        chain_id=f"smoke-{uuid4().hex}", domain="bbh", stage_widths=widths,
        generation_caps=caps, deadline_unix_s=time.time() + 90,
    )
    prompts = ["Give a one-sentence example of a regular polygon."]
    start = time.monotonic()
    counts = []
    with ThreadPoolExecutor(max_workers=max(widths)) as workers:
        for stage, width in enumerate(widths):
            prior = "\n".join(prompts)
            futures = [
                workers.submit(
                    _generate, url, args.model, f"{prior}\nRestate briefly (branch {idx + 1}):",
                    {**metadata, "stage": stage, "member": idx}, caps[stage],
                )
                for idx in range(width)
            ]
            outputs = [f.result() for f in futures]
            prompts = [text for text, _ in outputs]
            counts.append([n for _, n in outputs])
    print(json.dumps(dict(chain_id=metadata["chain_id"], topology=widths,
                          completion_tokens=counts, seconds=round(time.monotonic() - start, 3))))


if __name__ == "__main__":
    main()
