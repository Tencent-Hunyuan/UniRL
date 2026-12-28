"""Spawned vLLM runtime used by the direct rollout engine."""

from __future__ import annotations

import math
import os
import traceback
from multiprocessing.connection import Connection
from typing import Any, Dict, List

SUPPORTED_VLLM_VERSION = "0.28.0"


class ProtocolError(RuntimeError):
    pass


def center_rows_from_choices(choices: Any, top_k: int) -> tuple[List[int], List[float]]:
    """Top-``top_k`` ``(ids, logprobs)`` from one vLLM per-token logprob dict; ``-inf`` pads short rows."""
    items = sorted(choices.items(), key=lambda item: float(item[1].logprob), reverse=True)[:top_k]
    ids = [int(token_id) for token_id, _ in items]
    lps = [float(entry.logprob) for _, entry in items]
    ids.extend([0] * (top_k - len(ids)))
    lps.extend([float("-inf")] * (top_k - len(lps)))
    return ids, lps


def sampled_logprob(choices: Any, token_id: int) -> float:
    """Processed log-prob of the sampled token; raises if missing or non-finite."""
    selected = choices.get(token_id)
    if selected is None:
        raise RuntimeError(f"vLLM omitted sampled token {token_id} from processed logprobs")
    logprob = float(selected.logprob)
    if not math.isfinite(logprob):
        raise RuntimeError(
            f"vLLM sampled token {token_id} has non-finite processed logprob {logprob!r} (outside truncated support)"
        )
    return logprob


def recv_request(connection: Connection, *, last_request_id: int) -> Dict[str, Any]:
    message = connection.recv()
    if not isinstance(message, dict):
        raise ProtocolError(f"request must be a mapping, got {type(message).__name__}")
    request_id = message.get("request_id")
    if type(request_id) is not int or request_id != last_request_id + 1:
        raise ProtocolError(f"request_id={request_id!r}, expected the next monotonic id {last_request_id + 1}")
    command = message.get("command")
    if not isinstance(command, str) or not command:
        raise ProtocolError(f"request has invalid command={command!r}")
    return message


def send_response(
    connection: Connection,
    request: Dict[str, Any],
    *,
    ok: bool,
    result: Any,
    error: BaseException | None = None,
) -> None:
    response = {
        "request_id": request["request_id"],
        "command": request["command"],
        "ok": ok,
        "result": result,
    }
    if error is not None:
        response.update(
            {
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
        )
    connection.send(response)


def engine_process_main(
    connection: Connection,
    *,
    config: Dict[str, Any],
    visible_devices: List[str],
) -> None:
    """Own the vLLM interpreter and serve synchronous control messages."""
    os.setsid()
    startup_request: Dict[str, Any] | None = None
    llm = None
    try:
        startup_request = recv_request(connection, last_request_id=0)
        if startup_request["command"] != "startup":
            raise ProtocolError(f"first vLLM command must be 'startup', got {startup_request['command']!r}")

        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(visible_devices)
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        # vLLM native IPC handles contain PyTorch reducer objects that cannot
        # cross EngineCore's msgspec channel. Match vLLM's official HTTP IPC
        # client: pickle+base64 inside this trusted local runtime boundary.
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

        from vllm import LLM, SamplingParams
        from vllm import __version__ as vllm_version
        from vllm.config import WeightTransferConfig

        if vllm_version != SUPPORTED_VLLM_VERSION:
            raise RuntimeError(f"vLLM rollout requires vllm=={SUPPORTED_VLLM_VERSION}; got {vllm_version}")
        engine_kwargs = dict(config["engine_kwargs"])
        engine_kwargs["dtype"] = config["dtype"]
        engine_kwargs["trust_remote_code"] = config["trust_remote_code"]
        if config["model_revision"]:
            engine_kwargs["revision"] = config["model_revision"]
        if config["tokenizer_revision"]:
            engine_kwargs["tokenizer_revision"] = config["tokenizer_revision"]
        engine_kwargs["distributed_executor_backend"] = "mp"
        engine_kwargs["enable_sleep_mode"] = True
        engine_kwargs["enforce_eager"] = config["enforce_eager"]
        engine_kwargs["enable_prefix_caching"] = config["enable_prefix_caching"]
        engine_kwargs["enable_chunked_prefill"] = config["enable_chunked_prefill"]
        engine_kwargs["moe_backend"] = config["moe_backend"]
        engine_kwargs["logprobs_mode"] = config["logprobs_mode"]
        engine_kwargs["max_logprobs"] = config["max_logprobs"]
        engine_kwargs["worker_extension_cls"] = "unirl.rollout.engine.vllm.worker_extension.UniRLWeightSyncExtension"
        engine_kwargs["weight_transfer_config"] = WeightTransferConfig(backend="ipc")
        if config["quantization"] is not None:
            engine_kwargs["quantization"] = config["quantization"]
        llm = LLM(
            model=config["pretrained_model_ckpt_path"],
            tensor_parallel_size=config["tp_size"],
            **engine_kwargs,
        )
        worker_capabilities = llm.collective_rpc("unirl_weight_sync_capabilities")
        model_type = llm.model_config.hf_config.model_type
        send_response(
            connection,
            startup_request,
            ok=True,
            result={
                "event": "ready",
                "vllm_version": vllm_version,
                "process_group_id": os.getpgrp(),
                "model_type": model_type,
                "worker_capabilities": worker_capabilities,
            },
        )
    except BaseException as error:
        if startup_request is not None:
            try:
                send_response(connection, startup_request, ok=False, result=None, error=error)
            except (EOFError, BrokenPipeError, OSError):
                pass
        try:
            if llm is not None:
                llm.llm_engine.engine_core.shutdown(timeout=30.0)
        except BaseException:
            pass
        connection.close()
        return

    last_request_id = startup_request["request_id"]
    native_pending_header: Dict[str, Any] | None = None
    try:
        while True:
            try:
                message = recv_request(connection, last_request_id=last_request_id)
            except EOFError:
                break
            except ProtocolError:
                break
            last_request_id = message["request_id"]
            command = message.get("command")
            worker_receipts: Any = []
            try:
                if command == "generate":
                    payloads = list(message["payloads"])
                    prompts = [{"prompt_token_ids": list(payload["input_ids"])} for payload in payloads]
                    params = []
                    for payload in payloads:
                        values = dict(payload["sampling_params"])
                        if "max_new_tokens" in values:
                            values["max_tokens"] = values.pop("max_new_tokens")
                        top_k = int(payload.get("logprob_top_k") or 0)
                        values["logprobs"] = top_k if top_k > 0 else (0 if payload["return_logprob"] else None)
                        sampling_params = SamplingParams(**values)
                        if top_k > 0 and sampling_params.temperature != values["temperature"]:
                            raise RuntimeError(
                                "vLLM changed the requested temperature for score centering: "
                                f"{values['temperature']!r} -> {sampling_params.temperature!r}"
                            )
                        params.append(sampling_params)
                    outputs = llm.generate(prompts, params, use_tqdm=False)
                    result = []
                    for payload, req_out in zip(payloads, outputs, strict=True):
                        top_k = int(payload.get("logprob_top_k") or 0)
                        for completion in sorted(req_out.outputs, key=lambda item: item.index):
                            token_ids = [int(token) for token in completion.token_ids]
                            center_ids: List[List[int]] = []
                            center_log_probs: List[List[float]] = []
                            if completion.logprobs is None:
                                logprobs: List[float] = []
                            else:
                                if len(completion.logprobs) != len(token_ids):
                                    raise RuntimeError(
                                        "vLLM returned mismatched token/logprob lengths: "
                                        f"{len(token_ids)} vs {len(completion.logprobs)}"
                                    )
                                logprobs = []
                                for token_id, choices in zip(token_ids, completion.logprobs, strict=True):
                                    logprobs.append(sampled_logprob(choices, token_id))
                                    if top_k > 0:
                                        ids_row, lps_row = center_rows_from_choices(choices, top_k)
                                        center_ids.append(ids_row)
                                        center_log_probs.append(lps_row)
                            entry: Dict[str, Any] = {
                                "text": completion.text,
                                "token_ids": token_ids,
                                "logprobs": logprobs,
                                "finish_reason": "" if completion.finish_reason is None else completion.finish_reason,
                            }
                            if top_k > 0:
                                entry["center_ids"] = center_ids
                                entry["center_log_probs"] = center_log_probs
                            result.append(entry)
                elif command == "sleep":
                    llm.sleep(level=message["level"])
                    result = None
                elif command == "wake_up":
                    llm.wake_up(tags=message.get("tags"))
                    result = None
                elif command == "health":
                    result = True
                elif command == "init_native_weight_transfer":
                    init_info = message.get("init_info")
                    if not isinstance(init_info, dict):
                        raise ValueError("vLLM native IPC init requires init_info")
                    llm.init_weight_transfer_engine({"init_info": init_info})
                    result = None
                elif command == "start_native_weight_update":
                    header = message.get("header")
                    if not isinstance(header, dict):
                        raise ValueError("vLLM native IPC start requires a publication header")
                    if native_pending_header is not None:
                        raise RuntimeError("vLLM native IPC cannot replace an active publication")
                    from unirl.distributed.weight_sync.transfer.vllm_native_protocol import (
                        validate_publication_header,
                    )

                    validate_publication_header(
                        header,
                        tp_world_size=header.get("tp_world_size", 0),
                    )
                    llm.start_weight_update()
                    native_pending_header = dict(header)
                    result = None
                elif command == "update_native_weights":
                    if native_pending_header is None:
                        raise RuntimeError("vLLM native IPC update requires start first")
                    update_info = message.get("update_info")
                    if not isinstance(update_info, dict):
                        raise ValueError("vLLM native IPC update requires update_info")
                    llm.update_weights({"update_info": update_info})
                    result = None
                elif command == "finish_native_weight_update":
                    header = message.get("header")
                    if not isinstance(header, dict) or native_pending_header != header:
                        raise RuntimeError("vLLM native IPC finish identifies the wrong publication")
                    llm.finish_weight_update()
                    worker_receipts = llm.collective_rpc(
                        "unirl_native_weight_sync_receipt",
                        kwargs={"header": header},
                    )
                    from unirl.distributed.weight_sync.transfer.vllm_native_protocol import (
                        validate_worker_receipts,
                    )

                    # Gate the worker-side version commit before replying across
                    # the process boundary. The parent validates the reply again.
                    validate_worker_receipts(
                        header,
                        worker_receipts,
                        fanout=header["tp_world_size"],
                    )
                    weight_version = str(message.get("weight_version") or header["model_version"])
                    llm.update_weight_version(weight_version)
                    prefix_cache_reset = False
                    if message.get("flush_cache", True):
                        prefix_cache_reset = bool(llm.reset_prefix_cache(reset_running_requests=True))
                        if not prefix_cache_reset:
                            raise RuntimeError("vLLM native IPC prefix-cache reset failed")
                    result = {
                        "status": "committed",
                        "model_version": header["model_version"],
                        "worker_receipts": worker_receipts,
                        "prefix_cache_reset": prefix_cache_reset,
                    }
                    native_pending_header = None
                elif command == "release_native_ipc":
                    llm.collective_rpc("unirl_native_ipc_collect")
                    result = None
                elif command == "shutdown":
                    result = None
                else:
                    raise ValueError(f"unknown vLLM command {command!r}")
            except BaseException as error:
                result = (
                    {
                        "status": "aborted",
                        "worker_receipts": worker_receipts,
                    }
                    if command
                    in {
                        "init_native_weight_transfer",
                        "start_native_weight_update",
                        "update_native_weights",
                        "finish_native_weight_update",
                        "release_native_ipc",
                    }
                    else None
                )
                send_response(connection, message, ok=False, result=result, error=error)
                if command in {
                    "init_native_weight_transfer",
                    "start_native_weight_update",
                    "update_native_weights",
                    "finish_native_weight_update",
                    "release_native_ipc",
                }:
                    break
            else:
                send_response(connection, message, ok=True, result=result)
                if command == "shutdown":
                    break
    finally:
        try:
            if llm is not None:
                llm.llm_engine.engine_core.shutdown(timeout=30.0)
            del llm
        finally:
            connection.close()


__all__ = ["engine_process_main"]
