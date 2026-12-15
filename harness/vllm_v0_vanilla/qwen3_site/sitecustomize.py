"""Minimal runtime registration of unmodified qwen3_moe.py in spawned V0 TP workers."""

import importlib.util
import os
import sys

_qwen3_path = os.environ.get("V0_ADAPTER_QWEN3_MOE_FILE")
if _qwen3_path and "vllm.model_executor.models.qwen3_moe" not in sys.modules:
    from vllm.model_executor.models import ModelRegistry

    _spec = importlib.util.spec_from_file_location(
        "vllm.model_executor.models.qwen3_moe", _qwen3_path
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _mod
    _spec.loader.exec_module(_mod)
    ModelRegistry.register_model("Qwen3MoeForCausalLM", _mod.Qwen3MoeForCausalLM)
