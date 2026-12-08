"""Exact frozen replay on the V1 output path, shared by both experiment arms."""

from importlib.metadata import version
import json
import logging
import os
from pathlib import Path

from vllm.v1.core.sched.scheduler import Scheduler


VLLM_VERSION = "0.34.0"
SUPPORTED_VLLM_VERSIONS = ("0.34.0", "0.32.0", "0.32.0+cu129")
TARGET_KEY = "ours1_replay_target"
logger = logging.getLogger(__name__)


class ReplayScheduler(Scheduler):
    """Keep the declared cap visible to scheduling and enforce the target at output.

    The replay length is stripped from SamplingParams before native admission.
    It is kept separately until completion, so neither native scheduling nor
    Ours1's forecasting can accidentally use it as a length prediction.
    """

    def __init__(self, vllm_config, *args, **kwargs):
        if version("vllm") not in SUPPORTED_VLLM_VERSIONS:
            raise RuntimeError(f"Frozen replay requires vLLM in {SUPPORTED_VLLM_VERSIONS}, got {version('vllm')}")
        if (
            vllm_config.scheduler_config.async_scheduling is not False
            or vllm_config.speculative_config is not None
            or vllm_config.kv_transfer_config is not None
        ):
            raise ValueError("Exact V1 replay requires synchronous, non-speculative local KV")
        super().__init__(vllm_config, *args, **kwargs)
        self._replay_targets: dict[str, int] = {}
        audit_path = os.environ.get("OURS1_V1_REPLAY_AUDIT")
        self._replay_audit = Path(audit_path) if audit_path else None

    def _record_replay(self, event, **fields):
        if self._replay_audit is not None:
            with self._replay_audit.open("a", encoding="utf-8") as stream:
                json.dump(dict(event=event, **fields), stream)
                stream.write("\n")

    def add_request(self, request):
        params = request.sampling_params
        extras = params.extra_args if params is not None else None
        if extras is not None and TARGET_KEY in extras:
            public = dict(extras)
            target = public.pop(TARGET_KEY)
            params.extra_args = public or None
            # This is a bench-only control; the driver validates this contract
            # too. Do not crash the engine if someone sends invalid wire data.
            if (
                type(target) is int and 1 <= target <= request.max_tokens
                and not request.resumable
                and params.ignore_eos and params.eos_token_id is None
                and not params.stop and not params.stop_token_ids
                and params.min_tokens == 0 and params.repetition_detection is None
                and request.num_prompt_tokens + request.max_tokens <= self.max_model_len
            ):
                self._replay_targets[request.request_id] = target
                self._record_replay("bound", request_id=request.request_id,
                                    declared_cap=request.max_tokens, target=target)
            else:
                logger.warning("Ignoring invalid exact replay request %s", request.request_id)
                self._record_replay("invalid", request_id=request.request_id)
        super().add_request(request)

    def _update_request_with_output(self, request, new_token_ids, is_stale=False):
        target = self._replay_targets.get(request.request_id)
        if target is None:
            return super()._update_request_with_output(request, new_token_ids, is_stale)
        declared = request.max_tokens
        request.max_tokens = target
        try:
            # Reuse V1's output trimming, status handling and accounting.
            # Crucially do not mutate SamplingParams or the model-runner cap.
            return super()._update_request_with_output(request, new_token_ids, is_stale)
        finally:
            request.max_tokens = declared

    def _free_request(self, request, delay_free_blocks=False):
        result = super()._free_request(request, delay_free_blocks=delay_free_blocks)
        target = self._replay_targets.pop(request.request_id, None)
        if target is not None:
            self._record_replay("finished", request_id=request.request_id,
                                target=target, actual=request.num_output_tokens,
                                declared_cap=request.max_tokens, status=request.status.name)
        return result
