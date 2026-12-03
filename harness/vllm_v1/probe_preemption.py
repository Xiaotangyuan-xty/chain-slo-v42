"""Exercise guarded replacement with two overdue, still-running frozen requests."""

import argparse
import asyncio
import json
import time

import aiohttp

from replay_http import Stream, build_payload, need


async def run(url):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as session:
        async def generate(name, target, deadline, signal):
            stage = [[{"prompt": "Continue with a numbered list of geographical terms. Item 1:",
                       "generation_cap": target, "output_tokens": target}]]
            payload = build_payload("ours1-replay", name, stage, "bbh", 0, 0, deadline)
            row = dict(target=target, output_tokens=0, finish_reason=None)
            stream = Stream(row)
            async with session.post(url + "/v1/completions", json=payload) as response:
                need(response.status == 200, f"preemption probe HTTP {response.status}")
                async for line in response.content:
                    stream.feed(line, time.monotonic())
                    if stream.tokens:
                        signal.set()
            stream.finalize()
            return row["output_tokens"]

        first = [asyncio.Event(), asyncio.Event()]
        overdue = time.time() + 4
        async with asyncio.TaskGroup() as group:
            victims = [
                group.create_task(generate(f"probe-victim-{i}", 512, overdue, flag))
                for i, flag in enumerate(first)
            ]
            await asyncio.wait_for(asyncio.gather(*(e.wait() for e in first)), timeout=25)
            await asyncio.sleep(max(0.0, overdue + 0.05 - time.time()))
            need(not any(t.done() for t in victims), "probe did not fill both native RUNNING slots")
            desired = await generate("probe-replacement", 32, time.time() + 90, asyncio.Event())
        return dict(replacement_tokens=desired, victim_tokens=[int(t.result()) for t in victims])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", required=True, type=int)
    a = p.parse_args()
    print(json.dumps(asyncio.run(run(f"http://127.0.0.1:{a.port}"))))
