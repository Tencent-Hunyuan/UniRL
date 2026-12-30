"""Generation drivers: t2i via diffusers, text via an OpenAI-compatible endpoint."""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import requests

from .checkpoints import ResolvedCkpt

T2I_KWARGS = {"steps": "num_inference_steps", "guidance": "guidance_scale", "height": "height", "width": "width"}


def _session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    return session


def image_path(images_dir: Path, prompt_idx: int, sample_idx: int) -> Path:
    return images_dir / f"p{prompt_idx:05d}_s{sample_idx}.png"


def t2i_jobs(
    prompts: List[str], images_dir: Path, samples_per_prompt: int, shard: Tuple[int, int]
) -> List[Tuple[int, int]]:
    """Missing (prompt, sample) jobs for this shard."""
    grid = [(p, s) for p in range(len(prompts)) for s in range(samples_per_prompt)]
    return [(p, s) for p, s in grid[shard[0] :: shard[1]] if not image_path(images_dir, p, s).exists()]


def _load_pipe(ckpt: ResolvedCkpt):
    import torch
    from diffusers import AutoPipelineForText2Image

    pipe = AutoPipelineForText2Image.from_pretrained(ckpt.base, torch_dtype=torch.bfloat16).to("cuda")
    if ckpt.adapter:
        from peft import PeftModel

        peft_model = PeftModel.from_pretrained(pipe.transformer, ckpt.adapter)
        lora_b = [p for name, p in peft_model.named_parameters() if ".lora_B." in name]
        if not lora_b or all(not p.abs().sum().item() for p in lora_b):
            raise SystemExit(f"adapter {ckpt.adapter} loaded no trained LoRA weights (all-zero lora_B)")
        pipe.transformer = peft_model.merge_and_unload().to(torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def run_t2i(
    prompts: List[str],
    images_dir: Path,
    ckpt: ResolvedCkpt,
    *,
    samples_per_prompt: int,
    batch_size: int,
    seed: int,
    gen_kwargs: Dict,
    publish_generation: Callable[[], object],
    shard: Tuple[int, int],
    linspace_sigmas: bool = False,
    prompt_seed: bool = False,
) -> None:
    jobs = t2i_jobs(prompts, images_dir, samples_per_prompt, shard)
    if not jobs:
        print("[t2i] all images present — nothing to generate")
        return
    import hashlib

    import numpy as np
    import torch

    pipe = _load_pipe(ckpt)
    call_kwargs = dict(gen_kwargs)
    if linspace_sigmas:
        steps = gen_kwargs["num_inference_steps"]
        call_kwargs["sigmas"] = list(np.linspace(1.0, 1.0 / steps, steps))

    def _seed(p: int, s: int) -> int:
        if prompt_seed:
            h = int.from_bytes(hashlib.sha256(prompts[p].encode()).digest()[:4], "big")
            return (seed + h + s) % (2**31)
        return seed + 1000 * p + s

    t0 = time.time()
    for i in range(0, len(jobs), batch_size):
        batch = jobs[i : i + batch_size]
        gen_dev = "cpu" if prompt_seed else "cuda"
        generators = [torch.Generator(gen_dev).manual_seed(_seed(p, s)) for p, s in batch]
        images = pipe(prompt=[prompts[p] for p, _ in batch], generator=generators, **call_kwargs).images
        if i == 0:
            publish_generation()
            images_dir.mkdir(parents=True, exist_ok=True)
        for (p, s), img in zip(batch, images):
            target = image_path(images_dir, p, s)
            tmp = target.with_suffix(".tmp.png")
            img.save(tmp, format="PNG")
            os.replace(tmp, target)
        done = i + len(batch)
        print(f"[t2i] {done}/{len(jobs)} images  ({(time.time() - t0) / done:.1f}s/img)", flush=True)


def read_completions(path: Path) -> List[Dict]:
    """Rows from a completions jsonl, skipping a torn trailing line from a killed run."""
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[text] skipping malformed line in {path} (interrupted write?)")
    return rows


def server_model_source(endpoint: str) -> Dict:
    with _session() as session:
        try:
            resp = session.get(f"{endpoint.rstrip('/')}/v1/models", timeout=30)
            resp.raise_for_status()
            card = resp.json()["data"][0]
            model = card["id"]
        except (requests.RequestException, KeyError, IndexError, TypeError) as exc:
            raise SystemExit(
                f"cannot identify the model at {endpoint}: {exc}; use --tag alone for offline scoring"
            ) from exc
    if not isinstance(model, str) or not model.strip():
        raise SystemExit(f"{endpoint}: /v1/models returned an empty or invalid model ID")
    return {"model": model, "model_root": card.get("root"), "model_parent": card.get("parent")}


def run_text(
    items: List[Dict],
    out_file: Path,
    endpoint: str,
    *,
    samples_per_prompt: int,
    request_params: Dict,
    prompt_suffix: str,
    publish_generation: Callable[[], object],
    concurrency: int = 8,
) -> None:
    """Sample ``samples_per_prompt`` completions per item from an OpenAI-compatible server into ``out_file``."""
    done = {(row["id"], row["sample"]) for row in read_completions(out_file)} if out_file.exists() else set()
    jobs = [(item, s) for item in items for s in range(samples_per_prompt) if (item["id"], s) not in done]
    if not jobs:
        print("[text] all completions present — nothing to generate")
        return

    url = f"{endpoint.rstrip('/')}/v1/chat/completions"
    lock = threading.Lock()
    abort = threading.Event()
    progress = {"done": 0}
    out = None

    def one(job: Tuple[Dict, int]) -> None:
        nonlocal out
        if abort.is_set():
            return
        item, s = job
        payload = dict(request_params, messages=[{"role": "user", "content": item["problem"] + prompt_suffix}])
        last_exc = None
        for attempt in range(3):
            if abort.is_set():
                return
            try:
                resp = session.post(url, json=payload, timeout=3600)
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"] or ""
                break
            except Exception as exc:  # noqa: BLE001 — retry any transport/server hiccup
                last_exc = exc
                if abort.wait(5 * (attempt + 1)):
                    return
        else:
            print(f"[text] FAILED {item['id']}#{s}: {last_exc}", flush=True)
            return
        with lock:
            if abort.is_set():
                return
            if out is None:
                try:
                    publish_generation()
                except BaseException:
                    abort.set()
                    raise
                out = files.enter_context(out_file.open("a"))
            out.write(json.dumps({"id": item["id"], "sample": s, "response": text}) + "\n")
            out.flush()
            progress["done"] += 1
            if progress["done"] % 20 == 0:
                print(f"[text] {progress['done']}/{len(jobs)}", flush=True)

    with _session() as session, ExitStack() as files, ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        try:
            for fut in as_completed(futures):
                fut.result()
        except BaseException:
            abort.set()
            for fut in futures:
                fut.cancel()
            raise
    print(f"[text] {progress['done']}/{len(jobs)} completions written to {out_file}")
