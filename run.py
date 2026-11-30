"""Run Agree-or-Ask on one benchmark against two vLLM servers (Perception Module served as 'vlm', Reasoning Module as 'llm').
Example: python run.py --benchmark mathvista --llm-name Qwen/Qwen3-8B
Writes one JSON line per item to <out>/<benchmark>_<variant>.jsonl; a rerun skips the items already written."""
import argparse
import asyncio
import json
import os

from aoa.data import BENCHMARKS, load
from aoa.loop import VARIANTS, AgreeOrAsk


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, choices=list(BENCHMARKS))
    ap.add_argument("--llm-name", required=True, help="Hugging Face id of the Reasoning Module (for its chat template)")
    ap.add_argument("--variant", default="split", choices=VARIANTS,
                    help="split: AoA (default); both, switch: the other two assignments of the descriptions (AoA-Both, AoA-Switch)")
    ap.add_argument("--vlm-url", default="http://localhost:8000/v1")
    ap.add_argument("--llm-url", default="http://localhost:8001/v1")
    ap.add_argument("--data-dir", default=os.environ.get("LMUData", "data"), help="folder with the VLMEvalKit TSV files")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--limit", type=int, default=0, help="first N items only")
    ap.add_argument("--concurrency", type=int, default=192, help="items in flight")
    a = ap.parse_args()

    items = load(a.benchmark, a.data_dir)
    items = items[:a.limit] if a.limit else items
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.benchmark}_{a.variant}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                done.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                pass
        if os.path.getsize(path) and open(path, "rb").read()[-1:] != b"\n":
            open(path, "a").write("\n")
    todo = [it for it in items if it["id"] not in done]
    print(f"{a.benchmark} / {a.variant}: {len(todo)} items to run, {len(done)} already in {path}", flush=True)

    aoa = AgreeOrAsk(a.vlm_url, a.llm_url, a.llm_name, a.variant)
    sem = asyncio.Semaphore(a.concurrency)
    with open(path, "a") as f:
        async def one(it):
            async with sem:
                try:
                    rec = await aoa.solve(it)
                except Exception as e:
                    print(f"item {it['id']} failed ({type(e).__name__}: {str(e)[:200]}); rerun to retry", flush=True)
                    return
                f.write(json.dumps(rec) + "\n")
                f.flush()
        await asyncio.gather(*[one(it) for it in todo])


if __name__ == "__main__":
    asyncio.run(main())
