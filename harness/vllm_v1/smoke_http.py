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
    ap.add_argument("--widths", default="1,3,1", help="comma-separated stage widths")
    ap.add_argument("--stagger-ms", type=int, default=0, help="delay after the first sibling submission")
    args = ap.parse_args()
    normalized = urlsplit(args.url)
    if (normalized.scheme != "http" or normalized.hostname not in ("127.0.0.1", "localhost", "::1")
            or normalized.username or normalized.password or normalized.path not in ("", "/")
            or normalized.query or normalized.fragment):
        ap.error("--url must be an HTTP loopback server origin")
    url = args.url.rstrip("/") + "/v1/completions"
    try:
        widths = tuple(map(int, args.widths.split(",")))
    except ValueError:
        ap.error("--widths must be comma-separated positive integers")
    if not 1 <= len(widths) <= 6 or not all(1 <= w <= 4 for w in widths):
        ap.error("smoke supports at most six stages with widths 1–4")
    if not 0 <= args.stagger_ms <= 1000:
        ap.error("--stagger-ms must be between 0 and 1000")
    caps = (16,) * len(widths)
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
            futures = []
            for idx in range(width):
                futures.append(workers.submit(
                    _generate, url, args.model, f"{prior}\nRestate briefly (branch {idx + 1}):",
                    {**metadata, "stage": stage, "member": idx}, caps[stage],
                ))
                if idx == 0 and width > 1 and args.stagger_ms:
                    time.sleep(args.stagger_ms / 1000)
            outputs = [f.result() for f in futures]
            prompts = [text for text, _ in outputs]
            counts.append([n for _, n in outputs])
    print(json.dumps(dict(chain_id=metadata["chain_id"], topology=widths,
                          completion_tokens=counts, seconds=round(time.monotonic() - start, 3))))


if __name__ == "__main__":
    main()
