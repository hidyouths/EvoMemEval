# 脚本解析：v6
#集成skillrl为memory_setting

# ── Redirect temp/cache dirs to /data3 BEFORE any heavy imports ──
import os as _os
_DATA3_TMP = "/data3/caiyishuo/gxy/tmp"
_os.makedirs(_DATA3_TMP, exist_ok=True)
for _k in ("TMPDIR", "TMP", "TEMP"):
    _os.environ.setdefault(_k, _DATA3_TMP)
_os.environ.setdefault("HF_HOME", "/data3/caiyishuo/gxy/cache/huggingface")
_os.environ.setdefault("TRANSFORMERS_CACHE", "/data3/caiyishuo/gxy/cache/huggingface")
_os.environ.setdefault("TORCH_HOME", "/data3/caiyishuo/gxy/cache/torch")
_os.environ.setdefault("HF_HUB_OFFLINE", "1")
_os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
_os.environ.setdefault(
    "_JAVA_OPTIONS",
    f"-Xms128m -Xmx1g -Djava.io.tmpdir={_DATA3_TMP}",
)
# ─────────────────────────────────────────────────────────────

import argparse
import ast
import copy
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.util
import json
import logging
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from litellm import completion, embedding
from api_usage_tracker import record_api_usage

# EvolveLab path setup
_EVOLVELAB_ROOT = Path("/data3/caiyishuo/gxy/code/MemEvolve-main/Flash-Searcher-main")
if str(_EVOLVELAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_EVOLVELAB_ROOT))

from EvolveLab.memory_types import (
    MemoryType,
    MemoryItemType,
    MemoryStatus,
    MemoryRequest,
    MemoryResponse,
    MemoryItem,
    TrajectoryData,
    PROVIDER_MAPPING,
)
from EvolveLab.config import get_memory_config
from EvolveLab.base_memory import BaseMemoryProvider

logger = logging.getLogger(__name__)
_PROVIDER_IMPORT_LOCK = threading.Lock()
_AGENTBOARD_IMPORT_LOCK = threading.Lock()
logging.getLogger("LiteLLM").setLevel(logging.WARNING)
logging.getLogger("litellm").setLevel(logging.WARNING)


DEFAULT_OPENAI_API_BASE = "https://api.gptplus5.com/v1"
# Do NOT hard-code API keys in repository. Leave empty so callers must
# provide via CLI `--api-key` or environment variable `OPENAI_API_KEY`.
DEFAULT_OPENAI_API_KEY = ""
DEFAULT_PLAYER_MODEL = "openai/gemini-3.1-flash-lite-preview"
DEFAULT_RETRIEVAL_MODEL = "text-embedding-large"
DEFAULT_FROZEN_MEMORY_STORAGE_ROOT = "/data3/caiyishuo/gxy/code/ScienceWorld/outputs_memory_storage"
DEFAULT_FROZEN_MEMORY_STORAGE_ROOT_SCIENCEWORLD = "/data3/caiyishuo/gxy/code/ScienceWorld/outputs_memory_storage_scienceworld"
DEFAULT_FROZEN_MEMORY_STORAGE_ROOT_SKILLRL = "/data3/caiyishuo/gxy/code/ScienceWorld/outputs_memory_storage_skillrl"
FIXED_K = 2
FIXED_M = 3


FRAMEWORK_REGISTRY: dict[str, dict[str, Any]] = {
    "no_memory": {
        "implemented": True,
        "description": "No-memory baseline setting.",
        "evolvelab": False,
        "player_memory_header": "",
    },
    "agent_kb": {
        "implemented": True,
        "description": "Agent Knowledge Base memory provider.",
        "evolvelab": True,
        "memory_type": "agent_kb",
        "player_memory_header": (
            "You are given retrieved knowledge from a prior-task knowledge base. "
            "Use it as guidance, but always obey current observations and valid actions."
        ),
    },
    "agent_workflow_memory": {
        "implemented": True,
        "description": "Agent Workflow Memory provider (AWM).",
        "evolvelab": True,
        "memory_type": "agent_workflow_memory",
        "player_memory_header": (
            "You are given retrieved workflow memory from prior related tasks. "
            "Use it as guidance, but always obey current observations and valid actions."
        ),
    },
    "expel": {
        "implemented": True,
        "description": "ExpeL provider with rule-based insights and past successful experiences.",
        "evolvelab": True,
        "memory_type": "expel",
        "player_memory_header": (
            "You are given ExpeL memory containing rule-like insights and past successful experiences. "
            "Apply insights as soft constraints, but obey current observations and valid actions."
        ),
    },
    "dynamic_cheatsheet": {
        "implemented": True,
        "description": "Dynamic Cheatsheet provider with cumulative updates.",
        "evolvelab": True,
        "memory_type": "dynamic_cheatsheet",
        "player_memory_header": (
            "You are given a Dynamic Cheatsheet from prior tasks. "
            "Use it as guidance, but always ground decisions in current observation and valid actions."
        ),
    },
    "skillweaver": {
        "implemented": True,
        "description": "SkillWeaver memory provider.",
        "evolvelab": True,
        "memory_type": "skillweaver",
        "player_memory_header": (
            "You are given skill memory from prior tasks. "
            "Use it as guidance, but always obey current observations and valid actions."
        ),
    },
    "mobilee": {
        "implemented": True,
        "description": "MobileE memory provider.",
        "evolvelab": True,
        "memory_type": "mobilee",
        "player_memory_header": (
            "You are given tips and shortcuts from prior tasks. "
            "Use them as guidance, but always obey current observations and valid actions."
        ),
    },
    "lightweight_memory": {
        "implemented": True,
        "description": "Lightweight Memory provider.",
        "evolvelab": True,
        "memory_type": "lightweight_memory",
        "player_memory_header": (
            "You are given lightweight memory from prior tasks. "
            "Use it as guidance, but always obey current observations and valid actions."
        ),
    },
    "cerebra_fusion_memory": {
        "implemented": True,
        "description": "Cerebra Fusion Memory provider.",
        "evolvelab": True,
        "memory_type": "cerebra_fusion_memory",
        "player_memory_header": (
            "You are given fused memory from prior tasks. "
            "Use it as guidance, but always obey current observations and valid actions."
        ),
    },
    "dilu": {
        "implemented": True,
        "description": "DiLu memory provider.",
        "evolvelab": True,
        "memory_type": "dilu",
        "player_memory_header": (
            "You are given DiLu memory from prior tasks. "
            "Use it as guidance, but always obey current observations and valid actions."
        ),
    },
    "generative": {
        "implemented": True,
        "description": "Generative memory provider.",
        "evolvelab": True,
        "memory_type": "generative",
        "player_memory_header": (
            "You are given generative memory from prior tasks. "
            "Use it as guidance, but always obey current observations and valid actions."
        ),
    },
    "voyager": {
        "implemented": True,
        "description": "Voyager memory provider.",
        "evolvelab": True,
        "memory_type": "voyager",
        "player_memory_header": (
            "You are given Voyager skill memory from prior tasks. "
            "Use it as guidance, but always obey current observations and valid actions."
        ),
    },
    "memp": {
        "implemented": True,
        "description": "MemP memory provider.",
        "evolvelab": True,
        "memory_type": "memp",
        "player_memory_header": (
            "You are given procedural memory from prior tasks. "
            "Use it as guidance, but always obey current observations and valid actions."
        ),
    },
    "evolver": {
        "implemented": True,
        "description": "Evolver memory provider.",
        "evolvelab": True,
        "memory_type": "evolver",
        "player_memory_header": (
            "You are given evolved principles from prior tasks. "
            "Use them as guidance, but always obey current observations and valid actions."
        ),
    },
    "skillrl": {
        "implemented": True,
        "description": "SkillRL skill-bank retrieval (embedding mode, local all-MiniLM-L6-v2).",
        "evolvelab": False,
        "skillrl": True,
        "player_memory_header": (
            "You are given SkillRL skill memory retrieved from a curated skill bank. "
            "Use it as guidance, but always obey current observations and valid actions."
        ),
    },
}


@dataclass
class UsageTotals:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_tokens: int = 0
    cost_usd: float = 0.0
    api_call_count: int = 0

    def add(self, usage: dict[str, Any]) -> None:
        self.prompt_tokens += int(usage.get("prompt_tokens", 0))
        self.completion_tokens += int(usage.get("completion_tokens", 0))
        self.cache_tokens += int(usage.get("cache_tokens", 0))
        self.cost_usd += float(usage.get("cost_usd", 0.0))
        self.api_call_count += int(usage.get("api_call_count", 1) or 1)

    def to_payload(self) -> dict[str, Any]:
        real_input = max(self.prompt_tokens - self.cache_tokens, 0)
        real_output = self.completion_tokens
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cache_tokens": self.cache_tokens,
            "cost_usd": self.cost_usd,
            "api_call_count": self.api_call_count,
            "real_input_tokens": real_input,
            "real_output_tokens": real_output,
        }


def _extract_text(response: Any) -> str:
    if hasattr(response, "choices"):
        choices = response.choices
        if choices and hasattr(choices[0], "message"):
            return choices[0].message.content or ""
    if isinstance(response, dict):
        choices = response.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", "") or ""
    return ""


def _extract_usage(response: Any) -> dict[str, Any]:
    usage_obj = getattr(response, "usage", None)
    if usage_obj is None and isinstance(response, dict):
        usage_obj = response.get("usage")

    def _get(obj: Any, key: str, default: Any = 0) -> Any:
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    prompt_tokens = int(_get(usage_obj, "prompt_tokens", 0) or 0)
    completion_tokens = int(_get(usage_obj, "completion_tokens", 0) or 0)
    cache_tokens = int(_get(usage_obj, "cache_tokens", 0) or 0)
    if cache_tokens == 0:
        cache_tokens = int(_get(usage_obj, "cache_read_tokens", 0) or 0)
    if cache_tokens == 0:
        cache_tokens = int(_get(usage_obj, "cache_read_input_tokens", 0) or 0)

    hidden = getattr(response, "_hidden_params", None)
    if hidden is None and isinstance(response, dict):
        hidden = response.get("_hidden_params")
    cost_usd = 0.0
    if isinstance(hidden, dict):
        cost_usd = float(hidden.get("response_cost", 0.0) or 0.0)
    if cost_usd == 0.0:
        cost_usd = float(_get(usage_obj, "cost", 0.0) or 0.0)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cache_tokens": cache_tokens,
        "cost_usd": cost_usd,
    }


def _record_api_usage_live(
    *,
    enabled: bool,
    api_key: str,
    model: str,
    usage: dict[str, Any],
    source: str,
    api_base: str,
) -> None:
    if not enabled:
        return
    if not str(api_key or "").strip():
        return
    try:
        record_api_usage(
            api_key=api_key,
            model=model,
            usage=usage,
            source=source,
            api_base=api_base,
        )
    except Exception as exc:
        logger.warning(f"live api usage ledger update failed: {exc}")


def _extract_json_block(text: str) -> Optional[dict[str, Any]]:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except Exception:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.S)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except Exception:
            pass
    broad = re.search(r"(\{.*\})", stripped, flags=re.S)
    if broad:
        try:
            return json.loads(broad.group(1))
        except Exception:
            return None
    return None


def _to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            out[str(k)] = _to_jsonable(v)
        return out
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(v) for v in value]
    try:
        return str(value)
    except Exception:
        return "<non_serializable>"


def _to_bool_scalar(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes", "y", "success", "succeeded", "done", "completed", "win", "won"}:
            return True
        if text in {"false", "0", "no", "n", "fail", "failed", "error", "not_done", "incomplete"}:
            return False
    return None


def _extract_task_success_from_info(info: Any) -> Optional[bool]:
    if isinstance(info, list):
        for item in info:
            flag = _extract_task_success_from_info(item)
            if flag is not None:
                return flag
        return None
    if not isinstance(info, dict):
        return None

    candidate_keys = (
        "success",
        "is_success",
        "task_success",
        "task_completed",
        "completed",
        "done",
        "won",
        "win",
    )
    for key in candidate_keys:
        if key not in info:
            continue
        raw = info.get(key)
        if isinstance(raw, list) and raw:
            raw = raw[0]
        flag = _to_bool_scalar(raw)
        if flag is not None:
            return flag
    return None


def _build_model_input_messages(llm_meta: dict[str, Any]) -> list[dict[str, Any]]:
    input_obj = llm_meta.get("input", {}) if isinstance(llm_meta.get("input", {}), dict) else {}

    system_prompt = str(input_obj.get("system_prompt", "") or "")
    user_prompt = str(input_obj.get("user_prompt", "") or "")
    context_payload = {
        "task_name": input_obj.get("task_name", ""),
        "task_description": input_obj.get("task_description", ""),
        "variation_idx": input_obj.get("variation_idx"),
        "step_idx": input_obj.get("step_idx"),
        "observation": input_obj.get("observation", ""),
        "goal_progress": input_obj.get("goal_progress", ""),
        "inventory": input_obj.get("inventory", ""),
        "valid_actions": input_obj.get("valid_actions", []),
        "memory_context": input_obj.get("memory_context", ""),
    }

    messages: list[dict[str, Any]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt})
    if user_prompt.strip():
        messages.append({"role": "user", "content": user_prompt})

    has_context = any(
        context_payload.get(k)
        for k in [
            "task_name",
            "task_description",
            "variation_idx",
            "step_idx",
            "observation",
            "goal_progress",
            "inventory",
            "valid_actions",
            "memory_context",
        ]
    )
    if has_context:
        messages.append({
            "role": "context",
            "content": _to_jsonable(context_payload),
        })
    return messages


def _retry_with_backoff(
    fn,
    *,
    max_retries: int,
    retry_backoff_seconds: float,
    verbose_progress: bool = False,
    log_prefix: str = "retry_call",
):
    attempts = max(1, int(max_retries) + 1)
    last_error: Optional[Exception] = None
    for attempt_idx in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_error = exc
            if attempt_idx >= attempts - 1:
                break
            wait_seconds = max(0.0, float(retry_backoff_seconds) * (2 ** attempt_idx))
            if verbose_progress:
                print(
                    f"[{log_prefix}] retry {attempt_idx + 1}/{attempts - 1} "
                    f"after error: {type(exc).__name__}: {exc}. "
                    f"sleep={wait_seconds:.1f}s",
                    flush=True,
                )
            if wait_seconds > 0:
                time.sleep(wait_seconds)
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"{log_prefix} failed without exception")


def _llm_call(
    model_name: str,
    api_base: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    timeout_seconds: float,
    max_retries: int,
    retry_backoff_seconds: float,
    verbose_progress: bool = False,
    log_prefix: str = "llm_call",
) -> tuple[str, dict[str, Any]]:
    last_error: Optional[Exception] = None
    empty_text_retried = False
    attempts = max(1, int(max_retries) + 1)
    for attempt_idx in range(attempts):
        try:
            response = completion(
                model=model_name,
                api_base=api_base,
                api_key=api_key,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout_seconds,
            )
            text = _extract_text(response)
            usage = _extract_usage(response)
            if text.strip():
                return text, usage
            if not empty_text_retried:
                empty_text_retried = True
                if verbose_progress:
                    print(f"[{log_prefix}] empty text response, retry once", flush=True)
                response_retry = completion(
                    model=model_name,
                    api_base=api_base,
                    api_key=api_key,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout_seconds,
                )
                text_retry = _extract_text(response_retry)
                usage_retry = _extract_usage(response_retry)
                merged_usage = {
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)) + int(usage_retry.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)) + int(usage_retry.get("completion_tokens", 0)),
                    "cache_tokens": int(usage.get("cache_tokens", 0)) + int(usage_retry.get("cache_tokens", 0)),
                    "cost_usd": float(usage.get("cost_usd", 0.0)) + float(usage_retry.get("cost_usd", 0.0)),
                }
                if text_retry.strip():
                    return text_retry, merged_usage
                if verbose_progress:
                    print(f"[{log_prefix}] empty text response after one extra retry", flush=True)
                return "", merged_usage
            return text, usage
        except Exception as exc:
            last_error = exc
            if attempt_idx >= attempts - 1:
                break
            wait_seconds = max(0.0, retry_backoff_seconds * (2 ** attempt_idx))
            if verbose_progress:
                print(
                    f"[{log_prefix}] retry {attempt_idx + 1}/{attempts - 1} "
                    f"after error: {type(exc).__name__}: {exc}. "
                    f"sleep={wait_seconds:.1f}s"
                )
            if wait_seconds > 0:
                time.sleep(wait_seconds)
    if last_error is not None:
        raise last_error
    raise RuntimeError("Unexpected LLM call failure without exception.")


def _embedding_call(
    model_name: str,
    api_base: str,
    api_key: str,
    text: str,
    timeout_seconds: float,
    max_retries: int,
    retry_backoff_seconds: float,
    verbose_progress: bool = False,
    log_prefix: str = "embedding_call",
    usage_totals: Optional[UsageTotals] = None,
    live_ledger_enabled: bool = False,
    live_ledger_source: str = "",
) -> Optional[list[float]]:
    try:
        response = _retry_with_backoff(
            lambda: embedding(
                model=model_name,
                api_base=api_base,
                api_key=api_key,
                input=[text],
                timeout=timeout_seconds,
            ),
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
            verbose_progress=verbose_progress,
            log_prefix=log_prefix,
        )
    except Exception:
        return None

    if usage_totals is not None:
        usage = _extract_usage(response)
        usage_totals.add({
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            "cache_tokens": int(usage.get("cache_tokens", 0) or 0),
            "cost_usd": float(usage.get("cost_usd", 0.0) or 0.0),
            "api_call_count": 1,
        })
        _record_api_usage_live(
            enabled=live_ledger_enabled,
            api_key=api_key,
            model=model_name,
            usage={
                "api_call_count": 1,
                "real_input_tokens": max(
                    int(usage.get("prompt_tokens", 0) or 0)
                    - int(usage.get("cache_tokens", 0) or 0),
                    0,
                ),
                "real_output_tokens": int(usage.get("completion_tokens", 0) or 0),
            },
            source=live_ledger_source,
            api_base=api_base,
        )

    data = getattr(response, "data", None)
    if data is None and isinstance(response, dict):
        data = response.get("data")
    if not data:
        return None

    first = data[0]
    if isinstance(first, dict):
        return first.get("embedding")
    return getattr(first, "embedding", None)


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a <= 0 or norm_b <= 0:
        return 0.0
    return dot / ((norm_a ** 0.5) * (norm_b ** 0.5))


def _token_overlap_score(query: str, doc: str) -> float:
    query_tokens = set(re.findall(r"[a-zA-Z0-9_]+", query.lower()))
    doc_tokens = set(re.findall(r"[a-zA-Z0-9_]+", doc.lower()))
    if not query_tokens or not doc_tokens:
        return 0.0
    inter = len(query_tokens & doc_tokens)
    union = len(query_tokens | doc_tokens)
    return float(inter) / float(union)


class LiteLLMModelWrapper:
    """Wrapper around litellm to provide an OpenAIServerModel-compatible interface
    for EvolveLab providers that expect a callable model object."""

    def __init__(self, model_name: str, api_base: str, api_key: str,
                 temperature: float = 0.2, max_tokens: int = 1024,
                 timeout_seconds: float = 120.0, max_retries: int = 2,
                 retry_backoff_seconds: float = 2.0, verbose_progress: bool = False):
        self.model_id = model_name
        self.model_name = model_name
        self.api_base = api_base
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.verbose_progress = verbose_progress
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_cost_usd = 0.0
        self._api_call_count = 0

    def __call__(self, messages, stop_sequences=None, **kwargs):
        self._api_call_count += 1
        response = _retry_with_backoff(
            lambda: completion(
                model=self.model_name,
                api_base=self.api_base,
                api_key=self.api_key,
                messages=messages,
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                timeout=self.timeout_seconds,
            ),
            max_retries=self.max_retries,
            retry_backoff_seconds=self.retry_backoff_seconds,
            verbose_progress=self.verbose_progress,
            log_prefix="memory_model_llm",
        )
        usage = _extract_usage(response)
        self._total_prompt_tokens += usage.get("prompt_tokens", 0)
        self._total_completion_tokens += usage.get("completion_tokens", 0)
        self._total_cost_usd += usage.get("cost_usd", 0.0)

        content = _extract_text(response)

        class _ChatMessage:
            def __init__(self, content_text):
                self.content = content_text
                self.tool_calls = None
                self.role = "assistant"
        return _ChatMessage(content)

    def reset_total_counts(self):
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_cost_usd = 0.0
        self._api_call_count = 0


def _load_evolvelab_provider(
    args: dict[str, Any],
    storage_root: Path,
) -> Optional[BaseMemoryProvider]:
    """Load and initialize an EvolveLab memory provider based on args['memory_setting']."""
    framework_cfg = FRAMEWORK_REGISTRY[args["memory_setting"]]
    if not framework_cfg.get("evolvelab", False):
        return None

    memory_type_str = framework_cfg["memory_type"]
    try:
        memory_type = MemoryType(memory_type_str)
    except ValueError:
        raise ValueError(f"Invalid EvolveLab memory type: {memory_type_str}")

    if memory_type not in PROVIDER_MAPPING:
        raise ValueError(f"Memory type {memory_type_str} not in PROVIDER_MAPPING")

    local_model_candidates = [
        Path("/data3/caiyishuo/gxy/code/ScienceWorld/storage/models/sentence-transformers_all-MiniLM-L6-v2"),
        Path(__file__).resolve().parent / "storage" / "models" / "sentence-transformers_all-MiniLM-L6-v2",
        Path.cwd() / "storage" / "models" / "sentence-transformers_all-MiniLM-L6-v2",
    ]
    local_sentence_model_dir: Optional[Path] = None
    for candidate in local_model_candidates:
        if candidate.exists() and candidate.is_dir():
            local_sentence_model_dir = candidate.resolve()
            break

    class_name, module_name = PROVIDER_MAPPING[memory_type]
    with _PROVIDER_IMPORT_LOCK:
        module = __import__(f"EvolveLab.providers.{module_name}", fromlist=[class_name])
        if (
            local_sentence_model_dir is not None
            and hasattr(module, "SentenceTransformer")
            and not getattr(module, "_mb5_safe_sentence_transformer_patched", False)
        ):
            original_sentence_transformer = getattr(module, "SentenceTransformer")

            def _safe_sentence_transformer(*args: Any, **kwargs: Any) -> Any:
                try:
                    return original_sentence_transformer(*args, **kwargs)
                except Exception as exc:
                    msg = str(exc).lower()
                    is_retryable = (
                        "meta tensor" in msg
                        or "no data" in msg
                        or "couldn't connect" in msg
                        or "huggingface.co" in msg
                        or "offline mode" in msg
                        or "connection error" in msg
                        or "network" in msg
                    )
                    if not is_retryable:
                        raise

                    requested = str(args[0] if args else kwargs.get("model_name_or_path", "") or "")
                    requested_l = requested.lower()
                    looks_like_minilm = (
                        ("all-minilm-l6-v2" in requested_l)
                        or ("sentence-transformers_all-minilm-l6-v2" in requested_l)
                        or (requested == str(local_sentence_model_dir))
                    )
                    if not looks_like_minilm:
                        raise

                    retry_kwargs = dict(kwargs)
                    retry_kwargs.setdefault("device", "cpu")
                    retry_args = list(args)
                    if retry_args:
                        retry_args[0] = str(local_sentence_model_dir)
                    else:
                        retry_args = [str(local_sentence_model_dir)]
                    logger.warning(
                        "Retry SentenceTransformer load with local MiniLM path on CPU. "
                        "requested=%s err=%s",
                        requested,
                        exc,
                    )
                    return original_sentence_transformer(*retry_args, **retry_kwargs)

            setattr(module, "SentenceTransformer", _safe_sentence_transformer)
            setattr(module, "_mb5_safe_sentence_transformer_patched", True)
        provider_class = getattr(module, class_name)

    config = get_memory_config(memory_type)

    # Override storage paths to use run-specific directory
    provider_storage = storage_root / "evolvelab_storage" / memory_type_str
    provider_storage.mkdir(parents=True, exist_ok=True)

    # Update all path-like config keys to point to the run-specific storage
    for key in list(config.keys()):
        val = config[key]
        if isinstance(val, str) and ("storage" in key or "path" in key or "dir" in key or "file" in key):
            basename = Path(val).name
            config[key] = str(provider_storage / basename)

    # Optional: force retrieval top-k for provider-side retrieval.
    # Useful for point-wise build mode where each framework should retrieve top-k uniformly.
    forced_top_k = args.get("forced_provider_top_k")
    if forced_top_k is not None:
        try:
            forced_top_k_int = max(1, int(forced_top_k))
            config["top_k"] = forced_top_k_int
            if "search_top_k" in config:
                config["search_top_k"] = forced_top_k_int
        except Exception:
            pass

    if local_sentence_model_dir is not None:
        local_cache_dir = str(local_sentence_model_dir.parent)
        minilm_hf_id = "sentence-transformers/all-MiniLM-L6-v2"
        # Ensure offline env vars are set so SentenceTransformer won't try
        # to connect to HuggingFace Hub during model loading.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", local_cache_dir)
        if memory_type_str == "expel":
            config["embedding_model"] = str(local_sentence_model_dir)
        elif memory_type_str == "dynamic_cheatsheet":
            config["embedding_model"] = minilm_hf_id
            config["embedding_cache_dir"] = local_cache_dir
        elif memory_type_str == "agent_kb":
            config["model_cache_dir"] = local_cache_dir
        elif memory_type_str == "agent_workflow_memory":
            config["embedding_model_name"] = minilm_hf_id
            config["embedding_cache_dir"] = local_cache_dir
        elif memory_type_str == "evolver":
            config["embedding_model_name"] = minilm_hf_id
            config["embedding_cache_dir"] = local_cache_dir

    # SkillWeaver expects generated skills file to be discoverable by skills_dir reload logic.
    # Ensure skills_file_path is inside skills_dir to avoid "generated but not loaded" mismatch.
    if memory_type == MemoryType.SKILLWEAVER:
        skills_dir = config.get("skills_dir")
        skills_file_path = config.get("skills_file_path")
        if isinstance(skills_dir, str) and skills_dir.strip():
            skills_dir_path = Path(skills_dir)
        else:
            skills_dir_path = provider_storage / "skillweaver"
            config["skills_dir"] = str(skills_dir_path)
        skills_dir_path.mkdir(parents=True, exist_ok=True)

        file_name = "skillweaver_generated_skills.py"
        if isinstance(skills_file_path, str) and skills_file_path.strip():
            file_name = Path(skills_file_path).name or file_name
        config["skills_file_path"] = str(skills_dir_path / file_name)

    # Optional: preload frozen provider storage (read-only memory pool source).
    if args.get("use_frozen_memory_pool", False):
        frozen_root_raw = args.get("frozen_memory_storage_root")
        if frozen_root_raw:
            frozen_root = Path(frozen_root_raw).expanduser().resolve()
            frozen_provider_dir = frozen_root / memory_type_str
            if frozen_provider_dir.exists() and frozen_provider_dir.is_dir():
                for item in frozen_provider_dir.iterdir():
                    dst = provider_storage / item.name
                    if item.is_dir():
                        shutil.copytree(item, dst, dirs_exist_ok=True)
                    elif item.is_file():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(item, dst)
            else:
                logger.warning(
                    f"Frozen storage directory not found for provider={memory_type_str}: {frozen_provider_dir}"
                )

    # Create LLM model wrapper for providers that need it
    model_wrapper = LiteLLMModelWrapper(
        model_name=args["memory_model"],
        api_base=args["memory_api_base"],
        api_key=args["memory_api_key"],
        temperature=args["memory_temperature"],
        max_tokens=args["memory_max_tokens"],
        timeout_seconds=args["llm_timeout_seconds"],
        max_retries=args["llm_max_retries"],
        retry_backoff_seconds=args["llm_retry_backoff_seconds"],
        verbose_progress=args.get("verbose_progress", False),
    )
    config["model"] = model_wrapper

    provider = provider_class(config=config)
    init_ok = bool(provider.initialize())
    if not init_ok and memory_type_str in {
        "agent_kb",
        "agent_workflow_memory",
        "dynamic_cheatsheet",
        "evolver",
        "expel",
    }:
        retry_config = copy.deepcopy(config)
        if memory_type_str == "expel":
            retry_config["embedding_model"] = "sentence-transformers/all-MiniLM-L6-v2"
        provider = provider_class(config=retry_config)
        init_ok = bool(provider.initialize())
    if not init_ok:
        raise RuntimeError(f"Failed to initialize EvolveLab provider: {memory_type_str}")

    logger.info(f"EvolveLab provider loaded: {memory_type_str}")
    return provider


def _episode_result_to_trajectory_data(
    result: dict[str, Any],
    task_query: str,
) -> TrajectoryData:
    """Convert an episode result dict to EvolveLab TrajectoryData."""
    score = float(result.get("final_score", 0.0) or 0.0)
    is_completed = bool(result.get("is_completed", False))
    dataset_name = str(result.get("dataset", ""))
    is_harbor = "harbor_job_dir" in result

    trajectory_messages = []
    used_harbor_full_steps = False
    if is_harbor:
        traj_path_raw = str(result.get("harbor_agent_trajectory_path", "") or "").strip()
        if traj_path_raw:
            try:
                traj_path = Path(traj_path_raw)
                if traj_path.exists():
                    trajectory_obj = json.loads(traj_path.read_text())
                    for step in trajectory_obj.get("steps", []):
                        source = str(step.get("source", "assistant") or "assistant").strip().lower()
                        role = source if source in {"assistant", "user", "system", "tool"} else "assistant"
                        trajectory_messages.append({
                            "role": role,
                            "content": json.dumps(step, ensure_ascii=False),
                        })
                    used_harbor_full_steps = len(trajectory_messages) > 0
            except Exception:
                used_harbor_full_steps = False

    used_scienceworld_full_history = False
    if dataset_name == "scienceworld":
        history_file_raw = str(result.get("scienceworld_history_file", "") or "").strip()
        if history_file_raw:
            try:
                history_path = Path(history_file_raw)
                if history_path.exists() and history_path.is_file():
                    trajectory_messages.append({
                        "role": "assistant",
                        "content": history_path.read_text(encoding="utf-8"),
                    })
                    used_scienceworld_full_history = True
            except Exception:
                used_scienceworld_full_history = False

        if not used_scienceworld_full_history:
            history_obj = result.get("history")
            if history_obj:
                try:
                    trajectory_messages.append({
                        "role": "assistant",
                        "content": json.dumps(history_obj, ensure_ascii=False),
                    })
                    used_scienceworld_full_history = True
                except Exception:
                    used_scienceworld_full_history = False

    if not used_harbor_full_steps and not used_scienceworld_full_history:
        for turn in result.get("llm_turns", []):
            llm_meta = turn.get("llm", {})
            model_output = llm_meta.get("model_output", {}) if isinstance(llm_meta, dict) else {}
            turn_trajectory = turn.get("trajectory")
            if isinstance(turn_trajectory, dict) and turn_trajectory:
                trajectory_messages.append({
                    "role": "assistant",
                    "content": json.dumps(turn_trajectory, ensure_ascii=False),
                })
                continue
            trajectory_messages.append({
                "role": "assistant",
                "content": json.dumps({
                    "step": turn.get("step_idx"),
                    "action": turn.get("chosen_action", ""),
                    "reasoning": model_output.get("reasoning", ""),
                    "score": turn.get("score"),
                    "reward": turn.get("reward"),
                }, ensure_ascii=False),
            })

    has_nonempty_trajectory = len(trajectory_messages) > 0
    is_correct_for_memory = is_completed or score > 0.0
    task_success_for_memory = is_completed
    relaxed_ingest_stage = result.get("stage") in {"formation", "sequential"}
    if (
        not is_correct_for_memory
        and has_nonempty_trajectory
        and relaxed_ingest_stage
        and (is_harbor or dataset_name in {"aime2025", "webshop"})
    ):
        is_correct_for_memory = True
    if (
        not task_success_for_memory
        and has_nonempty_trajectory
        and relaxed_ingest_stage
        and (is_harbor or dataset_name in {"aime2025", "webshop"})
    ):
        task_success_for_memory = True

    return TrajectoryData(
        query=task_query,
        trajectory=trajectory_messages,
        result=result.get("final_score"),
        metadata={
            "is_correct": is_correct_for_memory,
            "task_idx": result.get("task_idx"),
            "task_name": result.get("task_name"),
            "variation_idx": result.get("variation_idx"),
            "is_completed": result.get("is_completed", False),
            "task_success": task_success_for_memory,
            "final_score": result.get("final_score", 0.0),
            "stage": result.get("stage", "formation"),
        },
    )


def _format_memory_response(response: MemoryResponse) -> str:
    """Convert a MemoryResponse to a human-readable memory context string."""
    if not response or not response.memories:
        return ""
    parts: list[str] = []
    for item in response.memories:
        content = item.content if isinstance(item.content, str) else json.dumps(item.content, ensure_ascii=False)
        if content.strip():
            parts.append(content.strip())
    return "\n\n".join(parts)


def _build_memory_guidance_from_items(memory_items: list[MemoryItem]) -> str:
    """Build memory guidance text aligned with FlashOAgents _get_memory_guidance style."""
    if not memory_items:
        return ""

    text_contents: list[str] = []
    tools_without_description: list[str] = []

    for memory_item in memory_items:
        item_type = ""
        if hasattr(memory_item, "type") and hasattr(memory_item.type, "value"):
            item_type = str(memory_item.type.value).lower()
        elif hasattr(memory_item, "type"):
            item_type = str(memory_item.type).lower()

        if item_type == "text":
            if isinstance(memory_item.content, str) and memory_item.content.strip():
                text_contents.append(memory_item.content.strip())
            elif memory_item.content is not None:
                serialized = json.dumps(memory_item.content, ensure_ascii=False)
                if serialized.strip():
                    text_contents.append(serialized.strip())
            continue

        if item_type == "api":
            tool = None
            tool_name = None
            tool_description = None
            has_text_content = False

            metadata = memory_item.metadata if hasattr(memory_item, "metadata") else {}
            if isinstance(metadata, dict) and "wrapped_tool" in metadata:
                tool = metadata["wrapped_tool"]
                tool_name = metadata.get("skill_name", getattr(tool, "name", None))
                tool_description = metadata.get("description", getattr(tool, "description", ""))
                if isinstance(memory_item.content, str) and memory_item.content.strip():
                    text_contents.append(memory_item.content.strip())
                    has_text_content = True
            elif hasattr(memory_item.content, "name") and hasattr(memory_item.content, "description"):
                tool = memory_item.content
                tool_name = getattr(tool, "name", None)
                tool_description = getattr(tool, "description", "")

            if tool and tool_name and not has_text_content:
                desc_text = tool_description or "No description available"
                tools_without_description.append(f"- {tool_name}: {desc_text}")
            continue

        # Fallback for unknown types
        if isinstance(memory_item.content, str) and memory_item.content.strip():
            text_contents.append(memory_item.content.strip())
        elif memory_item.content is not None:
            serialized = json.dumps(memory_item.content, ensure_ascii=False)
            if serialized.strip():
                text_contents.append(serialized.strip())

    combined_parts: list[str] = []
    if text_contents:
        combined_parts.extend(text_contents)
    if tools_without_description:
        tools_section = (
            "\n[New Tools Added by Memory System]\n"
            + "\n".join(tools_without_description)
            + "\nYou can now use these tools to help solve the task."
        )
        combined_parts.append(tools_section)

    if not combined_parts:
        return ""
    return "\n".join(combined_parts)


def _build_memory_guidance_from_response(response: Optional[MemoryResponse]) -> str:
    if not response or not response.memories:
        return ""
    return _build_memory_guidance_from_items(response.memories)


def _wrap_memory_guidance(guidance_text: str) -> str:
    if not guidance_text.strip():
        return ""
    return (
        "————Memory System Guidance————\n"
        f"{guidance_text}\n"
        "————End Memory————"
    )


def _compute_retrieval_scores(
    args: dict[str, Any],
    memory_items: list[MemoryItem],
    query: str,
    embedding_usage_totals: Optional[UsageTotals] = None,
) -> list[float]:
    """Compute retrieval scores for diagnostic output.

    For EvolveLab-backed frameworks, provider-side ranking/score is preferred and we
    avoid extra embedding API calls by default.
    """
    if not memory_items or not query.strip():
        return [0.0] * len(memory_items)

    framework_cfg = FRAMEWORK_REGISTRY.get(str(args.get("memory_setting", "")).strip(), {})
    disable_embedding = not bool(args.get("enable_retrieval_embedding", False))
    if bool(args.get("disable_retrieval_embedding", False)):
        disable_embedding = True
    skip_embedding = disable_embedding or bool(framework_cfg.get("evolvelab", False))
    if skip_embedding:
        scores: list[float] = []
        has_provider_score = False
        for item in memory_items:
            raw_score = getattr(item, "score", None)
            if raw_score is not None:
                has_provider_score = True
                try:
                    scores.append(float(raw_score))
                except Exception:
                    content = item.content if isinstance(item.content, str) else json.dumps(item.content, ensure_ascii=False)
                    scores.append(_token_overlap_score(query, content))
            else:
                content = item.content if isinstance(item.content, str) else json.dumps(item.content, ensure_ascii=False)
                scores.append(_token_overlap_score(query, content))

        if has_provider_score:
            return scores
        return scores

    query_emb = _embedding_call(
        model_name=args["retrieval_model"],
        api_base=args["retrieval_api_base"],
        api_key=args["retrieval_api_key"],
        text=query,
        timeout_seconds=args["llm_timeout_seconds"],
        max_retries=args["llm_max_retries"],
        retry_backoff_seconds=args["llm_retry_backoff_seconds"],
        verbose_progress=args.get("verbose_progress", False),
        log_prefix="embedding_query",
        usage_totals=embedding_usage_totals,
        live_ledger_enabled=bool(args.get("api_usage_live_ledger", False)),
        live_ledger_source=f"memory_bench_v5_live:retrieval:{args.get('run_name', '')}",
    )
    if query_emb is None:
        return [0.0] * len(memory_items)

    scores: list[float] = []
    for item in memory_items:
        content = item.content if isinstance(item.content, str) else json.dumps(item.content, ensure_ascii=False)
        item_emb = _embedding_call(
            model_name=args["retrieval_model"],
            api_base=args["retrieval_api_base"],
            api_key=args["retrieval_api_key"],
            text=content[:8000],
            timeout_seconds=args["llm_timeout_seconds"],
            max_retries=args["llm_max_retries"],
            retry_backoff_seconds=args["llm_retry_backoff_seconds"],
            verbose_progress=args.get("verbose_progress", False),
            log_prefix="embedding_item",
            usage_totals=embedding_usage_totals,
            live_ledger_enabled=bool(args.get("api_usage_live_ledger", False)),
            live_ledger_source=f"memory_bench_v5_live:retrieval:{args.get('run_name', '')}",
        )
        if item_emb is not None:
            scores.append(_cosine_similarity(query_emb, item_emb))
        else:
            scores.append(_token_overlap_score(query, content))
    return scores


def _parse_str_list(value: str) -> list[str]:
    """Parse a comma-separated string list."""
    out: list[str] = []
    for part in value.split(","):
        text = part.strip()
        if text:
            out.append(text)
    return out


def _serialize_memory_item(item: Any) -> dict[str, Any]:
    return {
        "id": item.id if hasattr(item, "id") else "",
        "content": item.content if isinstance(item.content, str) else json.dumps(item.content, ensure_ascii=False),
        "score": item.score if hasattr(item, "score") else 0.0,
        "type": (
            item.type.value
            if hasattr(item, "type") and hasattr(item.type, "value")
            else (str(item.type) if hasattr(item, "type") else "")
        ),
    }


def _collect_memory_pool_snapshot(provider: Optional[BaseMemoryProvider]) -> list[dict[str, Any]]:
    if provider is None:
        return []

    # SkillWeaver stores memory as generated skills metadata/registry, not embedding items.
    if hasattr(provider, "skills_metadata") and isinstance(getattr(provider, "skills_metadata"), dict):
        try:
            skills_metadata = getattr(provider, "skills_metadata")
            skills_registry = getattr(provider, "skills_registry", {})
            snapshot: list[dict[str, Any]] = []
            for skill_name in sorted(skills_metadata.keys()):
                meta = skills_metadata.get(skill_name, {}) or {}
                content = (
                    f"Skill: {skill_name}\n"
                    f"Description: {meta.get('description', '')}\n"
                    f"Module: {meta.get('module', '')}"
                )
                snapshot.append({
                    "id": f"skill_{skill_name}",
                    "content": content,
                    "score": 1.0,
                    "type": "api",
                    "skill_name": skill_name,
                    "skill_description": meta.get("description", ""),
                    "skill_module": meta.get("module", ""),
                    "has_callable": skill_name in skills_registry,
                })
            if snapshot:
                return snapshot
        except Exception:
            pass

    if hasattr(provider, "_items") and isinstance(getattr(provider, "_items"), list):
        try:
            return [_serialize_memory_item(item) for item in getattr(provider, "_items")]
        except Exception:
            pass

    try:
        snapshot_req = MemoryRequest(query="snapshot", context="", status=MemoryStatus.BEGIN)
        snapshot_resp = provider.provide_memory(snapshot_req)
        if snapshot_resp and snapshot_resp.memories:
            return [_serialize_memory_item(item) for item in snapshot_resp.memories]
    except Exception:
        pass
    return []


def _collect_provider_diagnostics(
    provider: Optional[BaseMemoryProvider],
    memory_pool_snapshot: list[dict[str, Any]],
) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {
        "provider_name": provider.__class__.__name__ if provider is not None else None,
        "memory_pool_size": len(memory_pool_snapshot),
        "memory_pool_item_ids": [str(item.get("id", "")) for item in memory_pool_snapshot],
    }

    type_counts: dict[str, int] = {}
    for item in memory_pool_snapshot:
        item_type = str(item.get("type", ""))
        type_counts[item_type] = type_counts.get(item_type, 0) + 1
    diagnostics["memory_pool_type_counts"] = type_counts

    if provider is None:
        return diagnostics

    if hasattr(provider, "skills_metadata") and isinstance(getattr(provider, "skills_metadata"), dict):
        skills_metadata = getattr(provider, "skills_metadata")
        skills_dir = getattr(provider, "skills_dir", "")
        skills_file_path = getattr(provider, "skills_file_path", "")
        skill_names = sorted(skills_metadata.keys())

        skill_files: list[str] = []
        if isinstance(skills_dir, str) and skills_dir and os.path.isdir(skills_dir):
            try:
                for filename in sorted(os.listdir(skills_dir)):
                    if filename.endswith(".py") and not filename.startswith("__"):
                        skill_files.append(str(Path(skills_dir) / filename))
            except Exception:
                pass

        diagnostics.update({
            "skillweaver_skill_count": len(skill_names),
            "skillweaver_skill_names": skill_names,
            "skillweaver_skill_files": skill_files,
            "skillweaver_skills_dir": skills_dir,
            "skillweaver_skills_file_path": skills_file_path,
        })

    return diagnostics


def _format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _render_progress_bar(done: int, total: int, width: int = 24) -> str:
    if total <= 0:
        return "[" + "-" * width + "]"
    safe_done = max(0, min(int(done), int(total)))
    ratio = safe_done / float(total)
    filled = int(round(ratio * width))
    filled = max(0, min(width, filled))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _atomic_write_text(path: Path, content: str) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(path)


_PROGRESS_LAST_LINE_LEN = 0
_PROGRESS_IO_LOCK = threading.Lock()


def _safe_write_json(
    path: Path,
    payload: dict[str, Any],
    label: str,
    fallback_payload: Optional[dict[str, Any]] = None,
) -> bool:
    attempts: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        ("pretty", payload, {"indent": 2}),
        ("compact", payload, {"separators": (",", ":")}),
    ]
    if fallback_payload is not None:
        attempts.extend([
            ("fallback_pretty", fallback_payload, {"indent": 2}),
            ("fallback_compact", fallback_payload, {"separators": (",", ":")}),
        ])

    for mode, data, kwargs in attempts:
        try:
            text = json.dumps(data, ensure_ascii=False, **kwargs)
            _atomic_write_text(path, text)
            if mode.startswith("fallback"):
                logger.warning(f"{label} written with fallback mode={mode}: {path}")
            return True
        except OSError as exc:
            if not _is_disk_quota_error(exc):
                raise
            logger.warning(
                f"{label} write failed in mode={mode} due to disk/quota error "
                f"(errno={getattr(exc, 'errno', None)}): {path}"
            )
            continue
    return False


def _safe_write_jsonl(
    path: Path,
    rows: list[dict[str, Any]],
    label: str,
    fallback_rows: Optional[list[dict[str, Any]]] = None,
) -> bool:
    attempts: list[tuple[str, list[dict[str, Any]]]] = [("rows", rows)]
    if fallback_rows is not None:
        attempts.append(("fallback_rows", fallback_rows))

    for mode, data_rows in attempts:
        try:
            lines = [json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in data_rows]
            text = "\n".join(lines)
            if lines:
                text += "\n"
            _atomic_write_text(path, text)
            if mode.startswith("fallback"):
                logger.warning(f"{label} written with fallback mode={mode}: {path}")
            return True
        except OSError as exc:
            if not _is_disk_quota_error(exc):
                raise
            logger.warning(
                f"{label} write failed in mode={mode} due to disk/quota error "
                f"(errno={getattr(exc, 'errno', None)}): {path}"
            )
            continue
    return False


def _append_jsonl_rows(
    path: Path,
    rows: list[dict[str, Any]],
    label: str,
) -> bool:
    if not rows:
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
                fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        return True
    except OSError as exc:
        if not _is_disk_quota_error(exc):
            raise
        logger.warning(
            f"{label} append failed due to disk/quota error "
            f"(errno={getattr(exc, 'errno', None)}): {path}"
        )
        return False


def _load_jsonl_rows(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    bad_lines = 0
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                bad_lines += 1
                logger.warning("%s skip malformed jsonl line %d: %s", label, line_no, path)
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    if bad_lines:
        logger.warning("%s loaded with %d malformed lines skipped: %s", label, bad_lines, path)
    return rows


def _print_progress(
    label: str,
    done: int,
    total: int,
    started_at: float,
) -> None:
    global _PROGRESS_LAST_LINE_LEN
    if total <= 0:
        return
    safe_done = max(0, min(int(done), int(total)))
    elapsed = time.time() - started_at
    rate = (elapsed / safe_done) if safe_done > 0 else 0.0
    eta = max(0.0, rate * (total - safe_done)) if safe_done > 0 else 0.0
    est_total = elapsed + eta
    pct = (safe_done / total) * 100.0
    bar = _render_progress_bar(safe_done, total)
    rate = (safe_done / elapsed) if elapsed > 1e-9 else 0.0
    rate_text = f"{rate:,.2f}it/s" if safe_done > 0 and rate > 0 else "?it/s"
    elapsed_txt = _format_duration(elapsed)
    eta_txt = _format_duration(eta)
    est_total_txt = _format_duration(est_total)
    line = (
        f"[progress] {label} {pct:5.1f}%|{bar}| {safe_done}/{total} "
        f"[{elapsed_txt}<{eta_txt}, {rate_text}, est_total={est_total_txt}]"
    )
    is_done = safe_done >= total
    with _PROGRESS_IO_LOCK:
        pad = " " * max(0, _PROGRESS_LAST_LINE_LEN - len(line))
        sys.stderr.write("\r\033[2K" + line + pad)
        if is_done:
            sys.stderr.write("\n")
            _PROGRESS_LAST_LINE_LEN = 0
        else:
            _PROGRESS_LAST_LINE_LEN = len(line)
        sys.stderr.flush()


def _print_task_start_progress(
    stage: str,
    task_name: str,
    done: int,
    total: int,
    started_at: float,
) -> None:
    if total <= 0:
        return
    next_idx = min(done + 1, total)
    compact_task_name = str(task_name).replace("\n", " ")
    if len(compact_task_name) > 60:
        compact_task_name = compact_task_name[:57] + "..."
    _print_progress(
        label=f"{stage} next={next_idx}/{total} task={compact_task_name}",
        done=done,
        total=total,
        started_at=started_at,
    )


def _parse_int_list(value: str) -> list[int]:
    out: list[int] = []
    for part in value.split(","):
        text = part.strip()
        if not text:
            continue
        out.append(int(text))
    return out


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip())
    cleaned = cleaned.strip("-")
    return cleaned or "unknown"


def _build_simplification_str(args: dict[str, Any]) -> str:
    simplifications: list[str] = []
    if args["teleport"]:
        simplifications.append("teleportAction")
    if args["self_watering_plants"]:
        simplifications.append("selfWateringFlowerPots")
    if args["open_containers"]:
        simplifications.append("openContainers")
    if args["open_doors"]:
        simplifications.append("openDoors")
    if args["no_electrical"]:
        simplifications.append("noElectricalAction")
    return args["simplifications_preset"] or ",".join(simplifications)


def _choose_action_with_llm(
    args: dict[str, Any],
    memory_context: str,
    task_name: str,
    task_description: str,
    variation_idx: int,
    step_idx: int,
    observation: str,
    goal_progress: str,
    inventory: str,
    valid_actions: list[Any],
    player_usage_totals: UsageTotals,
) -> tuple[str, dict[str, Any]]:
    candidates: list[str] = []
    for item in valid_actions:
        if isinstance(item, dict):
            c = str(item.get("action", "")).strip()
        else:
            c = str(item).strip()
        if c:
            candidates.append(c)
    candidates = [c for c in candidates if c]
    if not candidates:
        return "look around", {
            "model_output": {"reasoning": "fallback_no_candidates"},
            "raw_response": "",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cache_tokens": 0, "cost_usd": 0.0},
            "input": {
                "task_name": task_name,
                "task_description": task_description,
                "variation_idx": variation_idx,
                "step_idx": step_idx,
                "observation": observation,
                "goal_progress": goal_progress,
                "inventory": inventory,
                "valid_actions": [],
                "memory_context": memory_context,
                "system_prompt": args["player_system_prompt"],
                "user_prompt": "",
            },
            "candidate_actions": [],
            "parsed_action": "",
            "selected_action": "look around",
            "action_in_candidates": False,
            "fallback_reason": "no_candidates_fallback",
        }

    effective_system_prompt = args["player_system_prompt"]
    if memory_context.strip():
        effective_system_prompt = f"{effective_system_prompt}\n\n{memory_context}"

    dataset_name = str(args.get("dataset", "scienceworld"))
    prompt = (
        f"You are acting in {dataset_name}.\n"
        f"Task Name: {task_name}\n"
        f"Task Description: {task_description}\n"
        f"Variation Index: {variation_idx}\n"
        f"Step Index: {step_idx}\n\n"
        "Current Observation:\n"
        f"{observation}\n\n"
        "Goal Progress:\n"
        f"{goal_progress}\n\n"
        "Inventory:\n"
        f"{inventory}\n\n"
        "Valid Actions (must pick exactly one):\n"
        + "\n".join(f"- {c}" for c in candidates[:200])
        + "\n\nReturn strict JSON: {\"action\": \"...\", \"reasoning\": \"...\"}"
    )
    text, usage = _llm_call(
        model_name=args["player_model"],
        api_base=args["player_api_base"],
        api_key=args["player_api_key"],
        system_prompt=effective_system_prompt,
        user_prompt=prompt,
        temperature=args["player_temperature"],
        max_tokens=args["player_max_tokens"],
        timeout_seconds=args["llm_timeout_seconds"],
        max_retries=args["llm_max_retries"],
        retry_backoff_seconds=args["llm_retry_backoff_seconds"],
        verbose_progress=args["verbose_progress"],
        log_prefix="player_llm",
    )
    player_usage_totals.add(usage)
    _record_api_usage_live(
        enabled=bool(args.get("api_usage_live_ledger", False)),
        api_key=args.get("player_api_key", ""),
        model=args.get("player_model", ""),
        usage=usage,
        source=f"memory_bench_v5_live:player:{args.get('run_name', '')}",
        api_base=args.get("player_api_base", ""),
    )

    parsed = _extract_json_block(text) or {}
    parsed_action = str(parsed.get("action", "")).strip().lower()
    action = parsed_action
    candidate_set = {c.lower() for c in candidates}
    fallback_reason = ""
    if action not in candidate_set:
        action = random.choice(candidates).lower().strip()
        fallback_reason = "invalid_action_fallback"
        parsed["fallback_reason"] = fallback_reason
    return action, {
        "model_output": parsed,
        "raw_response": text,
        "usage": usage,
        "input": {
            "task_name": task_name,
            "task_description": task_description,
            "variation_idx": variation_idx,
            "step_idx": step_idx,
            "observation": observation,
            "goal_progress": goal_progress,
            "inventory": inventory,
            "valid_actions": candidates,
            "memory_context": memory_context,
            "system_prompt": effective_system_prompt,
            "user_prompt": prompt,
        },
        "candidate_actions": candidates,
        "parsed_action": parsed_action,
        "selected_action": action,
        "action_in_candidates": parsed_action in candidate_set,
        "fallback_reason": fallback_reason,
    }


def _finalize_episode_result(result: dict[str, Any]) -> dict[str, Any]:
    turns = result.get("llm_turns", [])
    if not isinstance(turns, list):
        turns = []

    compact_turns: list[dict[str, Any]] = []
    for idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        llm_meta = turn.get("llm", {}) if isinstance(turn.get("llm", {}), dict) else {}

        model_output = llm_meta.get("model_output", {})
        if not isinstance(model_output, dict):
            model_output = {"value": _to_jsonable(model_output)}

        usage = llm_meta.get("usage", {})
        if not isinstance(usage, dict):
            usage = {}

        existing_model_input = llm_meta.get("model_input", [])
        if isinstance(existing_model_input, list):
            model_input_messages = _to_jsonable(existing_model_input)
        else:
            model_input_messages = []
        if not model_input_messages:
            model_input_messages = _build_model_input_messages(llm_meta)

        compact_llm = {
            "model_input": model_input_messages,
            "model_output": _to_jsonable(model_output),
            "raw_response": str(llm_meta.get("raw_response", "") or ""),
            "usage": _to_jsonable(usage),
        }

        compact_turns.append({
            "step_idx": turn.get("step_idx", idx),
            "chosen_action": turn.get("chosen_action", ""),
            "reward": turn.get("reward", 0),
            "score": turn.get("score", 0),
            "is_completed": bool(turn.get("is_completed", False)),
            "llm": compact_llm,
        })

    result["llm_turns"] = compact_turns
    result.pop("trajectory_detailed", None)
    return result


class _AgentBoardNoOpTaskLogger:
    def __init__(self) -> None:
        self.last_example: dict[str, Any] = {}

    def log_example(
        self,
        id: Any,
        is_done: Any,
        reward: Any,
        grounding_accuracy: Any,
        score_change_record: Any,
        env_details: Any,
        trajectory: Any,
        example_prompt: Any = None,
    ) -> None:
        self.last_example = {
            "id": id,
            "is_done": bool(is_done),
            "reward": float(reward or 0.0),
            "grounding_accuracy": float(grounding_accuracy or 0.0),
            "score_change_record": score_change_record,
            "env_details": env_details if isinstance(env_details, dict) else {},
            "trajectory": trajectory if isinstance(trajectory, list) else [],
            "example_prompt": example_prompt,
        }


def _agentboard_use_parser(args: dict[str, Any]) -> bool:
    return not bool(args.get("agentboard_disable_parser", False))


def _extract_agentboard_action_text(raw_text: str) -> str:
    text = str(raw_text or "").strip()
    if not text:
        return ""

    lowered = text.lower()
    if "the task is completed" in lowered:
        return "the task is completed"

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines:
        lower_ln = ln.lower()
        if lower_ln.startswith("action:"):
            candidate = ln.split(":", 1)[1].strip()
            if candidate:
                return candidate

    first_line = lines[0] if lines else text
    if first_line.startswith("```"):
        for ln in lines[1:]:
            if not ln.startswith("```"):
                first_line = ln
                break
    return first_line.strip().strip('"').strip("'")


class AgentBoardLLMBridge:
    def __init__(
        self,
        args: dict[str, Any],
        player_usage_totals: UsageTotals,
        return_raw_text: bool = False,
    ) -> None:
        self.args = args
        self.player_usage_totals = player_usage_totals
        self.return_raw_text = bool(return_raw_text)
        self.context_length = 32768
        self.max_tokens = int(args.get("player_max_tokens", 512) or 512)
        self.engine = str(args.get("player_model", "bridge_llm"))
        self.xml_split = {
            "example": ["<example>", "</example>"],
            "text": ["", ""],
            "rule": ["", ""],
            "system_msg": ["", ""],
            "instruction": ["", ""],
            "goal": ["", ""],
        }
        self.call_records: list[dict[str, Any]] = []
        self.episode_stage = ""
        self.episode_task_name = ""
        self.episode_max_steps = 0
        self.episode_started_at = 0.0

    def set_episode_context(self, stage: str, task_name: str, max_steps: int) -> None:
        self.episode_stage = str(stage or "")
        self.episode_task_name = str(task_name or "")
        self.episode_max_steps = max(1, int(max_steps or 1))
        self.episode_started_at = time.time()

    def _print_episode_progress(self) -> None:
        if not bool(self.args.get("verbose_episode_progress", False)):
            return
        total = int(self.episode_max_steps or 0)
        if total <= 0:
            return
        done = int(len(self.call_records))
        every = max(1, int(self.args.get("progress_every_steps", 5) or 5))
        if not (done == 1 or done % every == 0 or done >= total):
            return

        elapsed = (time.time() - self.episode_started_at) if self.episode_started_at > 0 else 0.0
        rate = (elapsed / done) if done > 0 else 0.0
        eta = max(0.0, rate * (total - done)) if done > 0 else 0.0
        bar = _render_progress_bar(done, total)
        print(
            f"[episode_progress] stage={self.episode_stage} task={self.episode_task_name} "
            f"{bar} step={done}/{total} elapsed={_format_duration(elapsed)} "
            f"eta={_format_duration(eta)}"
        , flush=True)

    def num_tokens_from_messages(self, messages: list[dict[str, Any]]) -> int:
        total = 0
        for m in messages:
            content = str(m.get("content", "") if isinstance(m, dict) else m)
            total += max(1, len(content) // 4)
        return max(total, 1)

    def generate(self, system_message: str, prompt: str) -> tuple[bool, Optional[str]]:
        text, usage = _llm_call(
            model_name=self.args["player_model"],
            api_base=self.args["player_api_base"],
            api_key=self.args["player_api_key"],
            system_prompt=system_message,
            user_prompt=prompt,
            temperature=float(self.args.get("player_temperature", 0.2) or 0.2),
            max_tokens=int(self.args.get("player_max_tokens", 512) or 512),
            timeout_seconds=float(self.args.get("llm_timeout_seconds", 120.0) or 120.0),
            max_retries=int(self.args.get("llm_max_retries", 2) or 2),
            retry_backoff_seconds=float(self.args.get("llm_retry_backoff_seconds", 2.0) or 2.0),
            verbose_progress=bool(self.args.get("verbose_progress", False)),
            log_prefix="agentboard_player_llm",
        )
        action_text = _extract_agentboard_action_text(text)
        self.player_usage_totals.add(usage)
        _record_api_usage_live(
            enabled=bool(self.args.get("api_usage_live_ledger", False)),
            api_key=self.args.get("player_api_key", ""),
            model=self.args.get("player_model", ""),
            usage=usage,
            source=f"memory_bench_v5_live:player:{self.args.get('run_name', '')}",
            api_base=self.args.get("player_api_base", ""),
        )

        self.call_records.append({
            "system_prompt": str(system_message or ""),
            "user_prompt": str(prompt or ""),
            "raw_response": str(text or ""),
            "chosen_action": str(action_text or ""),
            "usage": usage,
        })
        self._print_episode_progress()
        return True, text if self.return_raw_text else action_text


def _ensure_agentboard_runtime_imports(task_names: Optional[list[str]] = None) -> dict[str, Any]:
    agentboard_pkg_root = Path("/data3/caiyishuo/gxy/code/AgentBoard-main/agentboard").resolve()
    if not agentboard_pkg_root.exists():
        raise FileNotFoundError(f"AgentBoard package dir not found: {agentboard_pkg_root}")
    if str(agentboard_pkg_root) not in sys.path:
        sys.path.insert(0, str(agentboard_pkg_root))

    with _AGENTBOARD_IMPORT_LOCK:
        common_dir = agentboard_pkg_root / "common"
        if common_dir.exists():
            existing_common = sys.modules.get("common")
            existing_common_paths = [str(x) for x in list(getattr(existing_common, "__path__", []) or [])]
            expected_common_path = str(common_dir)
            need_override_common = (existing_common is None) or (expected_common_path not in existing_common_paths)
            if need_override_common:
                common_pkg = types.ModuleType("common")
                common_pkg.__path__ = [expected_common_path]  # type: ignore[attr-defined]
                sys.modules["common"] = common_pkg

            registry_full_name = "common.registry"
            registry_path = common_dir / "registry.py"
            existing_registry = sys.modules.get(registry_full_name)
            existing_registry_file = str(getattr(existing_registry, "__file__", "") or "")
            if (existing_registry is None) or (Path(existing_registry_file).resolve() != registry_path.resolve()):
                spec = importlib.util.spec_from_file_location(registry_full_name, str(registry_path))
                if spec is None or spec.loader is None:
                    raise RuntimeError(f"Failed to load AgentBoard registry module: {registry_path}")
                module = importlib.util.module_from_spec(spec)
                sys.modules[registry_full_name] = module
                spec.loader.exec_module(module)

        env_dir = agentboard_pkg_root / "environment"
        if env_dir.exists():
            env_init_path = env_dir / "__init__.py"
            existing_env = sys.modules.get("environment")
            existing_env_file = str(getattr(existing_env, "__file__", "") or "")
            need_reload_env = (
                existing_env is None
                or not hasattr(existing_env, "load_environment")
                or not existing_env_file
                or Path(existing_env_file).resolve() != env_init_path.resolve()
            )
            if need_reload_env:
                spec = importlib.util.spec_from_file_location("environment", str(env_init_path))
                if spec is None or spec.loader is None:
                    raise RuntimeError(f"Failed to load AgentBoard environment package: {env_init_path}")
                module = importlib.util.module_from_spec(spec)
                sys.modules["environment"] = module
                spec.loader.exec_module(module)

            alfworld_env_pkg_name = "environment.alfworld"
            alfworld_env_pkg_dir = env_dir / "alfworld"
            if alfworld_env_pkg_dir.exists():
                existing_alfworld_env_pkg = sys.modules.get(alfworld_env_pkg_name)
                existing_alfworld_env_paths = [
                    str(x) for x in list(getattr(existing_alfworld_env_pkg, "__path__", []) or [])
                ]
                expected_alfworld_env_path = str(alfworld_env_pkg_dir)
                need_override_alfworld_env_pkg = (
                    existing_alfworld_env_pkg is None
                    or expected_alfworld_env_path not in existing_alfworld_env_paths
                )
                if need_override_alfworld_env_pkg:
                    alfworld_env_pkg = types.ModuleType(alfworld_env_pkg_name)
                    alfworld_env_pkg.__path__ = [expected_alfworld_env_path]  # type: ignore[attr-defined]
                    sys.modules[alfworld_env_pkg_name] = alfworld_env_pkg

        utils_dir = agentboard_pkg_root / "utils"
        utils_logging_dir = utils_dir / "logging"
        if utils_dir.exists():
            existing_utils = sys.modules.get("utils")
            existing_utils_paths = [str(x) for x in list(getattr(existing_utils, "__path__", []) or [])]
            expected_utils_path = str(utils_dir)
            need_override_utils = (existing_utils is None) or (expected_utils_path not in existing_utils_paths)
            if need_override_utils:
                utils_pkg = types.ModuleType("utils")
                utils_pkg.__path__ = [expected_utils_path]  # type: ignore[attr-defined]
                sys.modules["utils"] = utils_pkg

        if utils_logging_dir.exists():
            existing_utils_logging = sys.modules.get("utils.logging")
            existing_utils_logging_paths = [str(x) for x in list(getattr(existing_utils_logging, "__path__", []) or [])]
            expected_utils_logging_path = str(utils_logging_dir)
            need_override_utils_logging = (existing_utils_logging is None) or (
                expected_utils_logging_path not in existing_utils_logging_paths
            )
            if need_override_utils_logging:
                utils_logging_pkg = types.ModuleType("utils.logging")
                utils_logging_pkg.__path__ = [expected_utils_logging_path]  # type: ignore[attr-defined]
                sys.modules["utils.logging"] = utils_logging_pkg

        if "llm" not in sys.modules:
            llm_stub = types.ModuleType("llm")

            def _stub_load_llm(name: str, config: dict[str, Any]) -> Any:
                raise RuntimeError(
                    "AgentBoard attempted to build its internal llm via load_llm, "
                    "but memory_bench should pass an external llm bridge instance. "
                    f"name={name}"
                )

            llm_stub.load_llm = _stub_load_llm  # type: ignore[attr-defined]
            sys.modules["llm"] = llm_stub

        tasks_dir = agentboard_pkg_root / "tasks"
        if "tasks" not in sys.modules:
            pkg = types.ModuleType("tasks")
            pkg.__path__ = [str(tasks_dir)]  # type: ignore[attr-defined]
            sys.modules["tasks"] = pkg

        def _load_task_submodule(module_basename: str) -> Any:
            full_name = f"tasks.{module_basename}"
            if full_name in sys.modules:
                return sys.modules[full_name]
            module_path = tasks_dir / f"{module_basename}.py"
            spec = importlib.util.spec_from_file_location(full_name, str(module_path))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Failed to load AgentBoard task module: {module_path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[full_name] = module
            spec.loader.exec_module(module)
            return module

        def _load_env_submodule(full_name: str, module_path: Path) -> Any:
            existing = sys.modules.get(full_name)
            existing_file = str(getattr(existing, "__file__", "") or "")
            if existing is not None and existing_file and Path(existing_file).resolve() == module_path.resolve():
                return existing
            spec = importlib.util.spec_from_file_location(full_name, str(module_path))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Failed to load AgentBoard environment module: {module_path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[full_name] = module
            try:
                spec.loader.exec_module(module)
            except Exception as exc:
                if sys.modules.get(full_name) is module:
                    sys.modules.pop(full_name, None)
                if full_name == "environment.alfworld.alfworld_env":
                    msg = str(exc)
                    if ("libGL.so.1" in msg) or ("cv2" in msg):
                        logger.warning(
                            "Skip preloading %s due to headless dependency issue: %s",
                            full_name,
                            exc,
                        )
                        return None
                raise
            return module

        _load_task_submodule("base_task")
        requested = [str(x).strip().lower() for x in (task_names or ["alfworld", "babyai"]) if str(x).strip()]
        if not requested:
            requested = ["alfworld", "babyai"]

        alfworld_mod = None
        for tname in requested:
            if tname == "alfworld":
                alfworld_mod = _load_task_submodule("alfworld")
            elif tname == "babyai":
                _load_task_submodule("babyai")
                _load_env_submodule("environment.babyai_env", env_dir / "babyai_env.py")
            elif tname == "webshop":
                _load_task_submodule("webshop")
                _load_env_submodule("environment.webshop_env", env_dir / "webshop_env.py")

    from common.registry import registry  # type: ignore

    def load_task(
        name: str,
        run_config: dict[str, Any],
        llm_config: dict[str, Any],
        agent_config: dict[str, Any],
        env_config: dict[str, Any],
        llm: Any = None,
    ) -> Any:
        task_cls = registry.get_task_class(name)
        if task_cls is None:
            raise RuntimeError(f"AgentBoard task class not found in registry: {name}")
        return task_cls.from_config(run_config, llm_config, agent_config, env_config, llm=llm)

    def load_environment(name: str, config: dict[str, Any]) -> Any:
        env_cls = registry.get_environment_class(name)
        if env_cls is None:
            raise RuntimeError(f"AgentBoard environment class not found in registry: {name}")
        return env_cls.from_config(config)

    return {
        "load_task": load_task,
        "load_environment": load_environment,
        "alfworld_prefixes": dict(getattr(alfworld_mod, "prefixes", {})) if alfworld_mod is not None else {},
    }


def _append_memory_to_system_prompt(target: dict[str, Any], memory_context: str) -> None:
    if not memory_context.strip():
        return
    base_system = str(target.get("system_msg", "") or "")
    target["system_msg"] = (
        f"{base_system}\n\n{memory_context}".strip() if base_system else memory_context.strip()
    )


def _ensure_agentboard_log_dirs(log_path: str) -> str:
    resolved = str(Path(log_path).expanduser().resolve())
    Path(resolved).mkdir(parents=True, exist_ok=True)
    Path(resolved, "logs").mkdir(parents=True, exist_ok=True)
    return resolved


def _extract_stepwise_trace_from_trajectory(
    trajectory: list[dict[str, Any]],
    call_records: list[dict[str, Any]],
    is_completed: bool,
) -> tuple[list[dict[str, Any]], list[float], list[float]]:
    per_step: dict[int, dict[str, Any]] = {}
    for entry in trajectory:
        if not isinstance(entry, dict):
            continue
        entry_id = entry.get("id", 0)
        try:
            step_id = int(entry_id)
        except Exception:
            step_id = 0
        key = next((k for k in entry.keys() if k != "id"), "")
        if not key:
            continue
        per_step.setdefault(step_id, {})[key] = entry.get(key)

    action_step_ids = sorted([sid for sid, payload in per_step.items() if "Action" in payload])
    last_action_step = action_step_ids[-1] if action_step_ids else -1

    llm_turns: list[dict[str, Any]] = []
    reward_trace: list[float] = []
    score_trace: list[float] = [0.0]
    for call_idx, sid in enumerate(action_step_ids):
        payload = per_step.get(sid, {})
        action_text = str(payload.get("Action", "") or "")
        observation_text = str(payload.get("Observation", "") or "")
        reward_val = float(payload.get("Progress Rate", 0.0) or 0.0)
        call_meta = call_records[call_idx] if call_idx < len(call_records) else {}

        llm_meta = {
            "model_input": [
                {"role": "system", "content": str(call_meta.get("system_prompt", "") or "")},
                {"role": "user", "content": str(call_meta.get("user_prompt", "") or "")},
            ],
            "model_output": {"text": str(call_meta.get("raw_response", "") or "")},
            "raw_response": str(call_meta.get("raw_response", "") or ""),
            "usage": call_meta.get("usage", {}),
            "input": {
                "system_prompt": str(call_meta.get("system_prompt", "") or ""),
                "user_prompt": str(call_meta.get("user_prompt", "") or ""),
            },
        }

        turn_done = bool(is_completed and sid == last_action_step)
        llm_turns.append({
            "step_idx": int(len(llm_turns)),
            "chosen_action": action_text,
            "reward": reward_val,
            "score": reward_val,
            "is_completed": turn_done,
            "task_success": turn_done,
            "termination_reason": ("task_success" if turn_done else "max_step_reached"),
            "llm": llm_meta,
            "trajectory": {
                "observation": observation_text,
            },
        })
        reward_trace.append(reward_val)
        score_trace.append(reward_val)

    return llm_turns, reward_trace, score_trace


class ScienceWorldAdapter:
    def __init__(self, args: dict[str, Any]) -> None:
        from scienceworld import ScienceWorldEnv
        self.args = args
        self.env = ScienceWorldEnv(
            "", args["jar_path"], envStepLimit=args["env_step_limit"]
        )
        self.task_names = self.env.get_task_names()
        if args["task_num"] < 0 or args["task_num"] >= len(self.task_names):
            raise ValueError(f"Task index out of range: {args['task_num']}")
        self.task_idx = args["task_num"]
        self.task_name = self.task_names[self.task_idx]
        self.env.load(self.task_name, 0, "")
        self.max_variations = int(self.env.get_max_variations(self.task_name))
        self._store_episode_counter = 0

    def _build_job_dir(self, stage: str, variation_idx: int) -> Path:
        stage_tag = "sequential" if stage == "sequential" else "point_wise"
        setting_name = _safe_name(str(self.args.get("memory_setting", "no_memory")))
        task_name = _safe_name(self.task_name)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_name = (
            f"{stage_tag}_{setting_name}_{task_name}_v{int(variation_idx)}_{ts}_{self._store_episode_counter}"
        )
        base_dir = Path(self.args["scienceworld_jobs_dir"]).expanduser().resolve()
        job_dir = base_dir / folder_name
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir

    def run_one_episode(
        self,
        variation_idx: int,
        memory_context: str,
        player_usage_totals: UsageTotals,
        stage: str,
    ) -> dict[str, Any]:
        self.env.load(self.task_name, variation_idx, self.args["simplification_str"])
        initial_obs, initial_info = self.env.reset()
        score = float(initial_info.get("score", 0.0))
        is_completed = False
        step_idx = 0
        effective_step_limit = min(
            max(1, int(self.args["env_step_limit"])),
            max(1, int(self.args.get("max_step_idx", self.args["env_step_limit"]))),
        )
        current_observation = initial_obs
        reward_trace: list[float] = []
        score_trace: list[float] = [score]
        llm_turns: list[dict[str, Any]] = []
        task_description = str(self.env.get_task_description())
        if bool(self.args.get("verbose_episode_progress", False)):
            print(
                f"[episode_start] stage={stage} variation={variation_idx} "
                f"task={self.task_name}"
            , flush=True)

        while not is_completed and step_idx < effective_step_limit:
            if bool(self.args.get("verbose_episode_progress", False)):
                print(
                    f"[episode_step] stage={stage} variation={variation_idx} "
                    f"step={step_idx + 1}/{effective_step_limit} "
                    f"score={score:.2f}",
                    flush=True,
                )
            valid_actions = self.env.get_valid_action_object_combinations_with_templates()
            goal_progress = str(self.env.get_goal_progress())
            inventory = str(self.env.inventory())
            action, llm_meta = _choose_action_with_llm(
                args=self.args,
                memory_context=memory_context,
                task_name=self.task_name,
                task_description=task_description,
                variation_idx=variation_idx,
                step_idx=step_idx,
                observation=current_observation,
                goal_progress=goal_progress,
                inventory=inventory,
                valid_actions=valid_actions,
                player_usage_totals=player_usage_totals,
            )
            if action in {"exit", "quit"}:
                break
            observation, reward, is_completed, info = self.env.step(action)
            score = float(info.get("score", score))
            current_observation = observation
            reward_trace.append(float(reward))
            score_trace.append(score)
            llm_turns.append(
                {
                    "step_idx": step_idx,
                    "chosen_action": action,
                    "reward": reward,
                    "score": score,
                    "is_completed": is_completed,
                    "llm": llm_meta,
                }
            )
            step_idx += 1
            if bool(self.args.get("verbose_episode_progress", False)):
                every = max(1, int(self.args["progress_every_steps"]))
                if step_idx % every == 0 or is_completed:
                    print(
                        f"[episode_progress] stage={stage} variation={variation_idx} "
                        f"step={step_idx}/{effective_step_limit} "
                        f"score={score:.2f} done={is_completed}"
                    , flush=True)

        job_dir = self._build_job_dir(stage=stage, variation_idx=variation_idx)
        history_prefix = str(job_dir / "save_histories")
        existing_files = set(job_dir.glob("save_histories*.json"))
        self.env.store_run_history(
            self._store_episode_counter,
            notes={
                "agent": "memory_bench",
                "task_idx": self.task_idx,
                "task_name": self.task_name,
                "variation_idx": variation_idx,
                "final_score": score,
                "stage": stage,
            },
        )
        self.env.save_run_histories_buffer_if_full(
            history_prefix,
            max_per_file=self.args["max_episode_per_file"],
        )
        self.env.save_run_histories_buffer_if_full(
            history_prefix,
            max_per_file=self.args["max_episode_per_file"],
            force_save=True,
        )
        self._store_episode_counter += 1

        new_files = sorted(
            str(p.resolve())
            for p in job_dir.glob("save_histories*.json")
            if p not in existing_files
        )
        canonical_history_file = ""
        if new_files:
            src_history_file = Path(new_files[-1])
            canonical_path = job_dir / "save_histories.json"
            if src_history_file != canonical_path:
                shutil.copy2(src_history_file, canonical_path)
            canonical_history_file = str(canonical_path.resolve())
        history = self.env.get_run_history()

        return _finalize_episode_result({
            "task_idx": self.task_idx,
            "task_name": self.task_name,
            "variation_idx": variation_idx,
            "stage": stage,
            "final_score": score,
            "is_completed": is_completed,
            "reward_trace": reward_trace,
            "score_trace": score_trace,
            "history": history,
            "history_files": new_files,
            "scienceworld_job_dir": str(job_dir.resolve()),
            "scienceworld_history_file": canonical_history_file,
            "llm_turns": llm_turns,
            "task_description": task_description,
            "max_variations": self.max_variations,
        })


class AlfworldAdapter:
    """Adapter for running ALFWorld tasks in sequential memory-building mode."""

    def __init__(self, args: dict[str, Any]) -> None:
        try:
            import yaml
            import jsonlines
            import alfworld  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "alfworld adapter requires packages: pyyaml, jsonlines, alfworld. "
                "Please install AgentBoard alfworld dependencies first."
            ) from exc

        self.args = args
        self.yaml = yaml
        self.jsonlines = jsonlines
        self.alfworld_pkg = alfworld
        self.alfworld_env_module: Any = None
        self.alfworld_env_import_error: Exception | None = None
        try:
            import alfworld.agents.environment as alfworld_env_module  # type: ignore
            self.alfworld_env_module = alfworld_env_module
        except Exception as exc:
            # Commonly caused by Thor branch importing cv2/libGL in headless servers.
            self.alfworld_env_import_error = exc

        self.base_config_path = str(args["alfworld_base_config"])
        self.label_path = str(args["alfworld_label_path"])
        self.split = str(args.get("alfworld_split", "eval_out_of_distribution"))

        self._ensure_textworld_envinfos_compat()

        self.config = self._load_base_config()
        self.labeled_data = self._load_labels()
        self.task_catalog = self._build_task_catalog()
        self.max_variations = 1

    def _ensure_textworld_envinfos_compat(self) -> None:
        try:
            import textworld  # type: ignore
        except Exception:
            return

        original_envinfos = getattr(textworld, "EnvInfos", None)
        if original_envinfos is None:
            return
        if getattr(original_envinfos, "_mb5_compat_patched", False):
            return

        try:
            class CompatEnvInfos(original_envinfos):  # type: ignore[misc, valid-type]
                _mb5_compat_patched = True

                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    kwargs.pop("expert_type", None)
                    kwargs.pop("expert_plan", None)
                    super().__init__(*args, **kwargs)

            textworld.EnvInfos = CompatEnvInfos  # type: ignore[assignment]
            logger.warning(
                "Patched textworld.EnvInfos compatibility: ignore expert_type/expert_plan kwargs."
            )
        except Exception as exc:
            logger.warning("Failed to patch textworld.EnvInfos compatibility: %s", exc)

    def _load_alfred_tw_env_cls_fallback(self) -> Any:
        pkg_root = Path(self.alfworld_pkg.__file__).resolve().parent
        tw_module_path = pkg_root / "agents" / "environment" / "alfred_tw_env.py"
        if not tw_module_path.exists():
            raise RuntimeError(
                f"Cannot locate AlfredTWEnv module: {tw_module_path}. "
                "Please verify your alfworld installation path."
            )
        spec = importlib.util.spec_from_file_location(
            "alfworld_alfred_tw_env_fallback",
            str(tw_module_path),
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to create import spec for {tw_module_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        env_cls = getattr(module, "AlfredTWEnv", None)
        if env_cls is None:
            raise RuntimeError(f"AlfredTWEnv not found in fallback module: {tw_module_path}")
        return env_cls

    def _resolve_env_cls(self) -> Any:
        env_type = str(self.config.get("env", {}).get("type", "AlfredTWEnv"))
        if self.alfworld_env_module is not None:
            env_cls = getattr(self.alfworld_env_module, env_type, None)
            if env_cls is not None:
                if env_type == "AlfredTWEnv":
                    self._patch_alfred_tw_env_init_env(env_cls)
                return env_cls

        if env_type != "AlfredTWEnv":
            raise RuntimeError(
                f"ALFWorld env type '{env_type}' is unavailable in current runtime. "
                "Current fallback only supports AlfredTWEnv. "
                f"Original import error: {self.alfworld_env_import_error}"
            )

        logger.warning(
            "alfworld.agents.environment import failed (%s); falling back to direct AlfredTWEnv load.",
            self.alfworld_env_import_error,
        )
        env_cls = self._load_alfred_tw_env_cls_fallback()
        self._patch_alfred_tw_env_init_env(env_cls)
        return env_cls

    def _patch_alfred_tw_env_init_env(self, env_cls: Any) -> None:
        if getattr(env_cls, "_mb5_init_env_compat_patched", False):
            return

        original_init_env = env_cls.init_env

        def compat_init_env(env_self: Any, batch_size: int) -> Any:
            init_globals = getattr(original_init_env, "__globals__", {})
            textworld_mod = init_globals.get("textworld")
            if textworld_mod is None or not hasattr(textworld_mod, "gym"):
                return original_init_env(env_self, batch_size)

            training_method = env_self.config["general"]["training_method"]
            expert_type = env_self.config["env"].get("expert_type", "")
            if training_method == "dqn":
                infos = textworld_mod.EnvInfos(
                    won=True,
                    admissible_commands=True,
                    expert_type=expert_type,
                    expert_plan=False,
                    extras=["gamefile"],
                )
                max_nb_steps_per_episode = env_self.config["rl"]["training"]["max_nb_steps_per_episode"]
            elif training_method == "dagger":
                expert_plan = True if env_self.train_eval == "train" else False
                infos = textworld_mod.EnvInfos(
                    won=True,
                    admissible_commands=True,
                    expert_type=expert_type,
                    expert_plan=expert_plan,
                    extras=["gamefile"],
                )
                max_nb_steps_per_episode = env_self.config["dagger"]["training"]["max_nb_steps_per_episode"]
            else:
                raise NotImplementedError

            tw_gym = textworld_mod.gym
            env_id = tw_gym.register_games(
                env_self.game_files,
                infos,
                batch_size=batch_size,
                asynchronous=False,
                max_episode_steps=max_nb_steps_per_episode,
                wrappers=[],
            )

            maker_errors: list[str] = []
            makers: list[tuple[str, Any]] = []

            if hasattr(tw_gym, "make"):
                makers.append(("textworld.gym.make", tw_gym.make))
            gym_mod = init_globals.get("gym")
            if gym_mod is not None and hasattr(gym_mod, "make"):
                makers.append(("gym.make", gym_mod.make))
            try:
                import gymnasium as gymnasium_mod  # type: ignore
                makers.append(("gymnasium.make", gymnasium_mod.make))
            except Exception:
                pass

            for maker_name, maker in makers:
                try:
                    return maker(env_id)
                except Exception as maker_exc:
                    maker_errors.append(f"{maker_name}: {maker_exc}")

            raise RuntimeError(
                "Failed to create ALFWorld env after register_games. "
                + " | ".join(maker_errors)
            )

        env_cls.init_env = compat_init_env
        setattr(env_cls, "_mb5_init_env_compat_patched", True)

    def _load_base_config(self) -> dict[str, Any]:
        p = Path(self.base_config_path)
        if not p.exists():
            raise FileNotFoundError(f"ALFWorld base config not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            config = self.yaml.safe_load(f)
        return self._normalize_alfworld_config_paths(config, p)

    def _resolve_path_candidates(self, raw_path: str, base_config_path: Path) -> Path:
        candidate = Path(str(raw_path)).expanduser()
        if candidate.is_absolute() and candidate.exists():
            return candidate

        base_dir = base_config_path.parent
        # /.../AgentBoard-main/agentboard/environment/alfworld/base_config.yaml -> /.../AgentBoard-main
        repo_root = base_config_path.parents[3] if len(base_config_path.parents) >= 4 else base_dir
        search_bases = [Path.cwd(), base_dir, repo_root]

        for root in search_bases:
            p = (root / candidate).resolve()
            if p.exists():
                return p

        # fallback: keep a deterministic absolute path for downstream errors
        return (repo_root / candidate).resolve()

    def _normalize_alfworld_config_paths(self, config: dict[str, Any], base_config_path: Path) -> dict[str, Any]:
        cfg = copy.deepcopy(config)

        logic = cfg.get("logic", {})
        if isinstance(logic, dict):
            for key in ("domain", "grammar"):
                val = logic.get(key)
                if isinstance(val, str) and val.strip():
                    logic[key] = str(self._resolve_path_candidates(val, base_config_path))

        dataset = cfg.get("dataset", {})
        if isinstance(dataset, dict):
            for key in (
                "data_path",
                "eval_id_data_path",
                "eval_ood_data_path",
                "alfred_env",
                "vocab_path",
            ):
                val = dataset.get(key)
                if isinstance(val, str) and val.strip():
                    dataset[key] = str(self._resolve_path_candidates(val, base_config_path))

        return cfg

    def _load_labels(self) -> dict[str, dict[str, Any]]:
        p = Path(self.label_path)
        if not p.exists():
            raise FileNotFoundError(f"ALFWorld label file not found: {p}")
        out: dict[str, dict[str, Any]] = {}
        with p.open("r", encoding="utf-8") as f:
            for item in self.jsonlines.Reader(f):
                key = str(item.get("additional_info", {}).get("description", "")).strip()
                if key:
                    out[key] = dict(item)
        return out

    def _build_task_catalog(self) -> list[dict[str, Any]]:
        env_cls = self._resolve_env_cls()
        env = env_cls(self.config, train_eval=self.split)
        env.game_files.sort()

        catalog: list[dict[str, Any]] = []
        for idx, game_file in enumerate(env.game_files):
            game_file_str = str(game_file)
            task_name = "/".join(game_file_str.split("/")[-3:-1])
            label_row = self.labeled_data.get(task_name, {})
            catalog.append({
                "task_id": int(idx),
                "game_file": game_file_str,
                "task_name": task_name,
                "difficulty": str(label_row.get("difficulty", "unknown")),
                "subgoals": list(label_row.get("subgoals", [])) if isinstance(label_row.get("subgoals", []), list) else [],
            })
        return catalog

    @staticmethod
    def _parse_action(action: str) -> str:
        text = str(action).strip()
        if "put" in text:
            if " in " in text:
                text = text.replace(" in ", " in/on ")
            elif " on " in text:
                text = text.replace(" on ", " in/on ")
        if text.endswith("."):
            text = text[:-1].strip()
        return text

    @staticmethod
    def _process_observation(ob: str) -> str:
        text = str(ob)
        if text.startswith("You arrive at loc "):
            dot_idx = text.find(". ")
            if dot_idx >= 0:
                text = text[dot_idx + 2:]
        return text

    def _build_eval_ob_text(self, raw_reset_ob: Any, selected: dict[str, Any]) -> str:
        raw = ""
        if isinstance(raw_reset_ob, list) and raw_reset_ob:
            raw = str(raw_reset_ob[0])
        else:
            raw = str(raw_reset_ob or "")

        text = "\n".join(raw.split("\n\n")[1:]) if "\n\n" in raw else raw
        lines = [x.strip() for x in str(text).split("\n") if x and x.strip()]

        init_ob = lines[0] if lines else self._process_observation(raw)
        if not init_ob:
            init_ob = "You are in the environment."

        goal_line = ""
        for ln in lines:
            if "Your task is to:" in ln:
                goal_line = ln
                break

        if not goal_line:
            fallback_goal = str(selected.get("task_name", "the task")).replace("/", " ").strip()
            if not fallback_goal:
                fallback_goal = "the task"
            goal_line = f"Your task is to: {fallback_goal}"

        return f"{init_ob}\n{goal_line}"

    def get_prompt_task_description(self, task_idx: int) -> str:
        idx = int(task_idx)
        if idx < 0 or idx >= len(self.task_catalog):
            return ""
        selected = self.task_catalog[idx]
        fallback = str(selected.get("task_name", f"alfworld-{idx}"))
        try:
            env_shim = self._build_agentboard_env_shim(selected)
            reset_ob, _ = env_shim.reset()
            eval_ob = self._build_eval_ob_text(reset_ob, selected)
            for line in str(eval_ob).split("\n"):
                text = line.strip()
                marker = "Your task is to:"
                if marker in text:
                    desc = text.split(marker, 1)[1].strip()
                    if desc:
                        return desc
        except Exception:
            pass
        return fallback

    def _build_job_dir(self, stage: str, task_name: str, task_idx: int) -> Path:
        stage_tag = "sequential" if stage == "sequential" else "evaluation"
        setting_name = _safe_name(str(self.args.get("memory_setting", "no_memory")))
        task_name_safe = _safe_name(task_name or f"task_{task_idx}")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_name = f"{stage_tag}_{setting_name}_{task_name_safe}_id{int(task_idx)}_{ts}"
        base_dir = Path(self.args["alfworld_jobs_dir"]).expanduser().resolve()
        job_dir = base_dir / folder_name
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir

    def _build_agentboard_env_shim(self, selected: dict[str, Any]) -> Any:
        env_cls = self._resolve_env_cls()
        env = env_cls(self.config, train_eval=self.split)
        env.game_files = [str(selected["game_file"])]
        runtime_env = env.init_env(1)

        adapter = self
        task_name = str(selected.get("task_name", ""))
        difficulty = str(selected.get("difficulty", "unknown"))
        sub_goals = list(selected.get("subgoals", []))

        class _AlfworldEvalEnvShim:
            def __init__(self) -> None:
                self.runtime_env = runtime_env
                self.cur_task_name = task_name
                self.difficulty = difficulty
                self.sub_goals = [str(x) for x in sub_goals]
                self.finished_sub_goal = [0.0 for _ in range(len(self.sub_goals) + 1)]
                self.valid_actions: list[str] = []
                self.env_ob = ""
                self.reward = 0.0
                self.isdone = False

            def reset(self) -> tuple[Any, Any]:
                ob, info = self.runtime_env.reset()
                self.valid_actions = list(info.get("admissible_commands", [[]])[0]) if isinstance(info, dict) else []
                raw_ob = str(ob[0]) if ob and isinstance(ob, list) else ""
                after_intro = "\n".join(raw_ob.split("\n\n")[1:]) if "\n\n" in raw_ob else raw_ob
                lines = [x for x in after_intro.split("\n") if x.strip()]
                self.env_ob = lines[0].strip() if lines else ""
                self.finished_sub_goal = [0.0 for _ in range(len(self.sub_goals) + 1)]
                self.reward = 0.0
                self.isdone = False
                return ob, info

            def get_action_space(self) -> list[str]:
                return list(self.valid_actions)

            def _check_temperature_string(self, s: str, selected_obs: list[str]) -> None:
                for i, pattern in enumerate(selected_obs):
                    if i >= len(self.finished_sub_goal):
                        break
                    try:
                        if re.search(str(pattern), str(s or "")):
                            self.finished_sub_goal[i] = 1.0
                    except Exception:
                        continue

            @staticmethod
            def _extract_won_success(info: Any) -> bool:
                if not isinstance(info, dict):
                    return False
                won_val = info.get("won", False)
                if isinstance(won_val, list):
                    if not won_val:
                        return False
                    won_val = won_val[0]
                try:
                    return bool(won_val)
                except Exception:
                    return False

            def _get_reward(self) -> float:
                if self.isdone:
                    return 1.0
                return sum(self.finished_sub_goal) * 1.0 / max(1, len(self.finished_sub_goal))

            @staticmethod
            def _normalize_action_text(raw: str) -> str:
                """Normalize action text so that TextWorld PDDL recognises it.

                TextWorld grammar templates use ``with`` as the preposition for
                cool / heat / clean / slice actions (e.g. ``cool {o} with {r}``),
                but many LLMs produce ``using`` instead.  We rewrite ``using``
                to ``with`` for these verbs so the PDDL engine accepts the
                command.
                """
                text = raw
                for verb in ("cool ", "heat ", "clean ", "slice "):
                    if text.startswith(verb) and " using " in text:
                        text = text.replace(" using ", " with ", 1)
                        break
                return text

            def step(self, action: str) -> tuple[str, float, bool, Any]:
                info = None
                done_timeout_or_terminal = False
                action_text = str(action).strip()
                if action_text.endswith("."):
                    action_text = action_text[:-1]
                action_text = self._normalize_action_text(action_text)

                if action_text == "look":
                    observation, _, done_arr, info = self.runtime_env.step([action_text])
                    observation = [self.env_ob]
                    done_timeout_or_terminal = bool(done_arr[0]) if done_arr else False
                elif action_text == "check valid actions":
                    valid_actions = ", ".join(self.valid_actions)
                    observation = [f"Choose an action from these valid actions: {valid_actions}"]
                else:
                    observation, _, done_arr, info = self.runtime_env.step([action_text])
                    done_timeout_or_terminal = bool(done_arr[0]) if done_arr else False

                if ("go to" in action_text or "open" in action_text) and observation and "Nothing happens" not in observation[0]:
                    self.env_ob = str(observation[0])

                if isinstance(info, dict) and "admissible_commands" in info:
                    self.valid_actions = list(info.get("admissible_commands", [[]])[0])

                obs_raw = str(observation[0]) if observation else ""
                obs_processed = adapter._process_observation(obs_raw)
                won_success = self._extract_won_success(info)
                # Use info["won"] rather than done[0]: TextWorld's done[0]
                # is also True on episode timeout (max_episode_steps), which
                # would incorrectly yield reward=1.0 for timed-out tasks.
                self.isdone = bool(won_success)
                self._check_temperature_string(obs_processed, self.sub_goals)
                self.reward = self._get_reward()

                info_payload: dict[str, Any] = dict(info) if isinstance(info, dict) else {}
                info_payload["done_timeout_or_terminal"] = bool(done_timeout_or_terminal)
                info_payload["won_success"] = bool(won_success)
                return obs_processed, float(self.reward), self.isdone, info_payload

        return _AlfworldEvalEnvShim()

    def run_one_episode(
        self,
        task_idx: int,
        memory_context: str,
        player_usage_totals: UsageTotals,
        stage: str,
    ) -> dict[str, Any]:
        idx = int(task_idx)
        if idx < 0 or idx >= len(self.task_catalog):
            raise IndexError(f"ALFWorld task index out of range: {idx}, total={len(self.task_catalog)}")

        selected = self.task_catalog[idx]
        task_name = str(selected.get("task_name", f"task_{idx}"))
        imports = _ensure_agentboard_runtime_imports(task_names=["alfworld"])
        load_task = imports["load_task"]
        prefixes = imports["alfworld_prefixes"]

        bridge_llm = AgentBoardLLMBridge(self.args, player_usage_totals)
        log_path = _ensure_agentboard_log_dirs(
            str(Path(self.args.get("outputs_dir", "outputs_memory_v2")).expanduser().resolve())
        )
        run_config = {
            "max_num_steps": int(self.args.get("max_step_idx", self.args.get("env_step_limit", 50)) or 50),
            "baseline_dir": "/tmp",
            "log_path": log_path,
        }
        llm_config = {"name": "gpt"}
        agent_config = {
            "name": "VanillaAgent",
            "memory_size": 100,
            "need_goal": True,
            "init_prompt_path": "/data3/caiyishuo/gxy/code/AgentBoard-main/agentboard/prompts/VanillaAgent/alfworld_base.json",
            "check_actions": "check valid actions",
            "check_inventory": "inventory",
            "use_parser": _agentboard_use_parser(self.args),
        }
        env_config = {
            "name": "alfworld",
            "base_config": self.base_config_path,
            "split": self.split,
            "batch_size": 1,
            "label_path": self.label_path,
            "check_actions": "check valid actions",
            "check_inventory": "inventory",
            "init_prompt_path": agent_config["init_prompt_path"],
        }

        task = load_task("alfworld", run_config, llm_config, agent_config, env_config, llm=bridge_llm)
        task.agentboard = _AgentBoardNoOpTaskLogger()
        bridge_llm.set_episode_context(stage=stage, task_name=task_name, max_steps=int(run_config["max_num_steps"]))
        _append_memory_to_system_prompt(task.agent.init_prompt_dict, memory_context)
        if isinstance(getattr(task, "prompts", None), dict):
            _append_memory_to_system_prompt(task.prompts, memory_context)

        task.env = self._build_agentboard_env_shim(selected)
        ob, info = task.env.reset()
        raw_ob = self._build_eval_ob_text(ob, selected)
        name = str(selected.get("task_name", ""))
        examples = ""
        for k, v in prefixes.items():
            if name.startswith(k):
                try:
                    examples = "".join(task.prompts["examples"][v])
                except Exception:
                    examples = ""
                break

        score, is_completed, _, _, _ = task.evaluate_env(index=idx, ob=raw_ob, examples=examples)

        logged = task.agentboard.last_example if isinstance(task.agentboard, _AgentBoardNoOpTaskLogger) else {}
        trajectory = logged.get("trajectory", []) if isinstance(logged, dict) else []
        env_details = logged.get("env_details", {}) if isinstance(logged, dict) else {}
        llm_turns, reward_trace, score_trace = _extract_stepwise_trace_from_trajectory(
            trajectory=trajectory,
            call_records=bridge_llm.call_records,
            is_completed=is_completed,
        )
        goal_text = ""
        if trajectory and isinstance(trajectory[0], dict) and "Goal" in trajectory[0]:
            goal_text = str(trajectory[0].get("Goal", "") or "")

        final_score = float(score or 0.0)
        task_success = bool(is_completed)
        if task_success:
            termination_reason = "task_success"
        elif len(llm_turns) >= int(run_config["max_num_steps"]):
            termination_reason = "max_step_reached"
        else:
            termination_reason = "env_done"

        job_dir = self._build_job_dir(stage=stage, task_name=task_name, task_idx=idx)
        history_path = job_dir / "save_histories.json"
        history = {
            "dataset": "alfworld",
            "task_idx": idx,
            "task_name": task_name,
            "difficulty": str(env_details.get("difficulty", selected.get("difficulty", "unknown"))),
            "goal": goal_text,
            "stage": stage,
            "final_score": final_score,
            "is_completed": is_completed,
            "task_success": task_success,
            "termination_reason": termination_reason,
            "reward_trace": reward_trace,
            "score_trace": score_trace,
            "llm_turns": llm_turns,
        }
        history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

        return _finalize_episode_result({
            "task_idx": idx,
            "task_name": task_name,
            "variation_idx": 0,
            "stage": stage,
            "final_score": final_score,
            "is_completed": is_completed,
            "task_success": task_success,
            "termination_reason": termination_reason,
            "reward_trace": reward_trace,
            "score_trace": score_trace,
            "history": history,
            "history_files": [str(history_path.resolve())],
            "alfworld_job_dir": str(job_dir.resolve()),
            "alfworld_history_file": str(history_path.resolve()),
            "llm_turns": llm_turns,
            "task_description": goal_text,
            "max_variations": 1,
            "alfworld_difficulty": str(env_details.get("difficulty", selected.get("difficulty", "unknown"))),
        })


class BabyAIAdapter:
    """Adapter for running BabyAI tasks in sequential memory-building mode."""

    _cached_babyai_cls: Any = None

    def __init__(self, args: dict[str, Any]) -> None:
        self.args = args
        self.label_path = str(args["babyai_label_path"])
        self.level_ids = [int(x) for x in args.get("babyai_level_ids", [])]
        self.env_num_per_task = max(1, int(args.get("babyai_env_num_per_task", 1) or 1))
        self.base_seed = int(args.get("seed", 0) or 0)

        self.babyai_cls = self._load_babyai_env_cls()
        self.label_rows = self._load_label_rows()
        self.task_catalog = self._build_task_catalog()
        self.max_variations = 1

    def _load_babyai_env_cls(self) -> Any:
        if self.__class__._cached_babyai_cls is not None:
            return self.__class__._cached_babyai_cls

        for module_name in ("environment.babyai_env", "agentboard_babyai_env"):
            cached_module = sys.modules.get(module_name)
            if cached_module is None:
                continue
            env_cls = getattr(cached_module, "BabyAI", None)
            if env_cls is not None:
                self.__class__._cached_babyai_cls = env_cls
                return env_cls

        try:
            _ensure_agentboard_runtime_imports(task_names=["babyai"])
        except Exception as exc:
            logger.warning("preload AgentBoard runtime for BabyAI failed: %s", exc)

        for module_name in ("environment.babyai_env", "agentboard_babyai_env"):
            cached_module = sys.modules.get(module_name)
            if cached_module is None:
                continue
            env_cls = getattr(cached_module, "BabyAI", None)
            if env_cls is not None:
                self.__class__._cached_babyai_cls = env_cls
                return env_cls

        agentboard_babyai_path = Path(
            "/data3/caiyishuo/gxy/code/AgentBoard-main/agentboard/environment/babyai_env.py"
        )
        if agentboard_babyai_path.exists():
            module_name = "agentboard_babyai_env"
            existing_module = sys.modules.get(module_name)
            if existing_module is not None:
                env_cls = getattr(existing_module, "BabyAI", None)
                if env_cls is not None:
                    self.__class__._cached_babyai_cls = env_cls
                    return env_cls

            spec = importlib.util.spec_from_file_location(module_name, str(agentboard_babyai_path))
            if spec is not None and spec.loader is not None:
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                try:
                    spec.loader.exec_module(module)
                except Exception:
                    if sys.modules.get(module_name) is module:
                        del sys.modules[module_name]
                    raise
                env_cls = getattr(module, "BabyAI", None)
                if env_cls is not None:
                    self.__class__._cached_babyai_cls = env_cls
                    return env_cls

        raise RuntimeError(
            "Failed to resolve BabyAI environment class from AgentBoard runtime. "
            "Please verify AgentBoard babyai_env import path and dependencies."
        )

    def _load_label_rows(self) -> list[dict[str, Any]]:
        p = Path(self.label_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"BabyAI label file not found: {p}")
        out: list[dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                text = line.strip()
                if not text:
                    continue
                try:
                    item = json.loads(text)
                except Exception:
                    continue
                out.append(item if isinstance(item, dict) else {})
        return out

    @staticmethod
    def _extract_subgoals(label_row: dict[str, Any]) -> list[Any]:
        if not isinstance(label_row, dict):
            return []
        if "subgoals" in label_row and "subgoals_1" not in label_row:
            value = label_row.get("subgoals", [])
            return value if isinstance(value, list) else []

        keys = sorted([k for k in label_row.keys() if str(k).startswith("subgoals")])
        if not keys:
            return []
        merged: list[Any] = []
        for key in keys:
            v = label_row.get(key)
            if isinstance(v, list):
                merged.extend(v)
            elif v is not None:
                merged.append(v)
        return merged

    def _build_task_catalog(self) -> list[dict[str, Any]]:
        expected = len(self.level_ids) * self.env_num_per_task
        label_rows = list(self.label_rows)

        level_to_rows: dict[int, list[dict[str, Any]]] = {}
        for row in label_rows:
            if not isinstance(row, dict):
                continue
            level_raw = row.get("game_level", row.get("level_id", row.get("level")))
            if level_raw is None:
                continue
            try:
                lvl = int(level_raw)
            except Exception:
                continue
            if lvl not in self.level_ids:
                continue
            level_to_rows.setdefault(lvl, []).append(row)

        use_level_mapping = bool(level_to_rows)
        if label_rows and not use_level_mapping and len(label_rows) != expected:
            logger.warning(
                "BabyAI label rows mismatch; continuing with fallback mapping. "
                "expected=%d (levels=%d * env_num_per_task=%d), got=%d from %s",
                expected,
                len(self.level_ids),
                self.env_num_per_task,
                len(label_rows),
                self.label_path,
            )

        catalog: list[dict[str, Any]] = []
        row_idx = 0
        for level in self.level_ids:
            for offset in range(self.env_num_per_task):
                seed = self.base_seed + offset
                if use_level_mapping and level in level_to_rows and level_to_rows[level]:
                    rows_for_level = level_to_rows[level]
                    label_row = rows_for_level[offset % len(rows_for_level)]
                elif len(label_rows) == expected and row_idx < len(label_rows):
                    label_row = label_rows[row_idx]
                else:
                    label_row = {}
                row_idx += 1

                catalog.append({
                    "task_id": len(catalog),
                    "game_level": int(level),
                    "seed": int(seed),
                    "difficulty": str(label_row.get("difficulty", "unknown")),
                    "subgoals": self._extract_subgoals(label_row),
                    "task_name": f"BabyAI-level{int(level)}-seed{int(seed)}",
                })
        return catalog

    def _build_job_dir(self, stage: str, task_name: str, task_idx: int) -> Path:
        stage_tag = "sequential" if stage == "sequential" else "evaluation"
        setting_name = _safe_name(str(self.args.get("memory_setting", "no_memory")))
        task_name_safe = _safe_name(task_name or f"task_{task_idx}")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_name = f"{stage_tag}_{setting_name}_{task_name_safe}_id{int(task_idx)}_{ts}"
        base_dir = Path(self.args["babyai_jobs_dir"]).expanduser().resolve()
        job_dir = base_dir / folder_name
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir

    def run_one_episode(
        self,
        task_idx: int,
        memory_context: str,
        player_usage_totals: UsageTotals,
        stage: str,
    ) -> dict[str, Any]:
        idx = int(task_idx)
        if idx < 0 or idx >= len(self.task_catalog):
            raise IndexError(f"BabyAI task index out of range: {idx}, total={len(self.task_catalog)}")

        selected = self.task_catalog[idx]
        game_level = int(selected.get("game_level", 1))
        seed = int(selected.get("seed", self.base_seed))
        task_name = str(selected.get("task_name", f"babyai_task_{idx}"))
        imports = _ensure_agentboard_runtime_imports(task_names=["babyai"])
        load_task = imports["load_task"]

        bridge_llm = AgentBoardLLMBridge(self.args, player_usage_totals)
        log_path = _ensure_agentboard_log_dirs(
            str(Path(self.args.get("outputs_dir", "outputs_memory_v2")).expanduser().resolve())
        )
        run_config = {
            "max_num_steps": int(self.args.get("max_step_idx", 50) or 50),
            "baseline_dir": "/tmp",
            "log_path": log_path,
        }
        llm_config = {"name": "gpt"}
        agent_config = {
            "name": "VanillaAgent",
            "memory_size": 100,
            "need_goal": True,
            "init_prompt_path": "/data3/caiyishuo/gxy/code/AgentBoard-main/agentboard/prompts/VanillaAgent/babyai_vanilla_prompt.json",
            "check_actions": "check valid actions",
            "check_inventory": "inventory",
            "use_parser": _agentboard_use_parser(self.args),
        }

        label_payload = {
            "game_level": game_level,
            "difficulty": str(selected.get("difficulty", "unknown")),
            "subgoals": list(selected.get("subgoals", [])),
        }
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
            tf.write(json.dumps(label_payload, ensure_ascii=False) + "\n")
            single_label_path = tf.name

        try:
            env_config = {
                "name": "babyai",
                "seed": seed,
                "game_level": [game_level],
                "label_path": single_label_path,
                "env_num_per_task": 1,
                "check_actions": "check valid actions",
                "check_inventory": "inventory",
                "init_prompt_path": agent_config["init_prompt_path"],
            }
            task = load_task("babyai", run_config, llm_config, agent_config, env_config, llm=bridge_llm)
            task.agentboard = _AgentBoardNoOpTaskLogger()
            bridge_llm.set_episode_context(stage=stage, task_name=task_name, max_steps=int(run_config["max_num_steps"]))
            _append_memory_to_system_prompt(task.agent.init_prompt_dict, memory_context)

            original_cls_step = self.babyai_cls.step

            def _safe_babyai_cls_step(env_self: Any, action: Any) -> tuple[Any, float, bool, Any]:
                action_text = str(action or "").strip().lower().rstrip(".")
                if action_text in {"the task is completed", "task is completed", "completed", "done"}:
                    try:
                        cur_obs = str(env_self._get_obs())
                    except Exception:
                        cur_obs = ""
                    if "the task is completed" in cur_obs.lower():
                        info = dict(getattr(env_self, "infos", {}) or {})
                        info["action_is_valid"] = True
                        reward = float(getattr(env_self, "reward", 0.0) or 0.0)
                        return cur_obs, reward, True, info
                    return original_cls_step(env_self, "check available actions")
                return original_cls_step(env_self, action)

            self.babyai_cls.step = _safe_babyai_cls_step
            try:
                is_completed, score, _, _, _ = task.evaluate_env(0)
            finally:
                self.babyai_cls.step = original_cls_step
            logged = task.agentboard.last_example if isinstance(task.agentboard, _AgentBoardNoOpTaskLogger) else {}
            trajectory = logged.get("trajectory", []) if isinstance(logged, dict) else []
            env_details = logged.get("env_details", {}) if isinstance(logged, dict) else {}
            llm_turns, reward_trace, score_trace = _extract_stepwise_trace_from_trajectory(
                trajectory=trajectory,
                call_records=bridge_llm.call_records,
                is_completed=is_completed,
            )
            goal_text = ""
            if trajectory and isinstance(trajectory[0], dict) and "Goal" in trajectory[0]:
                goal_text = str(trajectory[0].get("Goal", "") or "")

            final_score = float(score or 0.0)
            task_success = bool(is_completed)
            if task_success:
                termination_reason = "task_success"
            elif len(llm_turns) >= int(run_config["max_num_steps"]):
                termination_reason = "max_step_reached"
            else:
                termination_reason = "env_done"
        finally:
            try:
                Path(single_label_path).unlink(missing_ok=True)
            except Exception:
                pass

        job_dir = self._build_job_dir(stage=stage, task_name=task_name, task_idx=idx)
        history_path = job_dir / "save_histories.json"
        history = {
            "dataset": "babyai",
            "task_idx": idx,
            "task_name": task_name,
            "babyai_level": game_level,
            "babyai_seed": seed,
            "difficulty": str(env_details.get("difficulty", selected.get("difficulty", "unknown"))),
            "goal": goal_text,
            "stage": stage,
            "final_score": final_score,
            "is_completed": is_completed,
            "task_success": task_success,
            "termination_reason": termination_reason,
            "reward_trace": reward_trace,
            "score_trace": score_trace,
            "llm_turns": llm_turns,
        }
        history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

        return _finalize_episode_result({
            "task_idx": idx,
            "task_name": task_name,
            "variation_idx": 0,
            "stage": stage,
            "final_score": final_score,
            "is_completed": is_completed,
            "task_success": task_success,
            "termination_reason": termination_reason,
            "reward_trace": reward_trace,
            "score_trace": score_trace,
            "history": history,
            "history_files": [str(history_path.resolve())],
            "babyai_job_dir": str(job_dir.resolve()),
            "babyai_history_file": str(history_path.resolve()),
            "llm_turns": llm_turns,
            "task_description": goal_text,
            "max_variations": 1,
            "babyai_level": game_level,
            "babyai_seed": seed,
            "babyai_difficulty": str(env_details.get("difficulty", selected.get("difficulty", "unknown"))),
        })


class WebshopAdapter:
    _shared_text_env: Any = None  # shared in-process text-mode env across episodes
    _shared_text_env_lock = threading.Lock()

    def __init__(self, args: dict[str, Any]) -> None:
        self.args = args
        self.label_path = str(args["webshop_label_path"])
        self.task_ids = [int(x) for x in args.get("webshop_task_ids", [])]
        self.web_url = str(args.get("webshop_web_url", "http://127.0.0.1:3000"))
        self.difficulties = self._load_difficulties()
        self.task_catalog = self._build_task_catalog()
        self.max_variations = 1

    def _load_difficulties(self) -> list[str]:
        rows: list[str] = []
        label_path = Path(self.label_path).expanduser()
        if not label_path.exists():
            return rows
        for line in label_path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except Exception:
                continue
            rows.append(str(obj.get("difficulty", "unknown")))
        return rows

    def _build_task_catalog(self) -> list[dict[str, Any]]:
        catalog: list[dict[str, Any]] = []
        for task_id in self.task_ids:
            difficulty = "unknown"
            if 0 <= int(task_id) < len(self.difficulties):
                difficulty = str(self.difficulties[int(task_id)])
            catalog.append({
                "task_id": int(task_id),
                "task_name": f"fixed_{int(task_id)}",
                "difficulty": difficulty,
            })
        return catalog

    def _build_job_dir(self, stage: str, task_name: str, task_idx: int) -> Path:
        stage_tag = "sequential" if stage == "sequential" else "evaluation"
        setting_name = _safe_name(str(self.args.get("memory_setting", "no_memory")))
        task_name_safe = _safe_name(task_name or f"task_{task_idx}")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_name = f"{stage_tag}_{setting_name}_{task_name_safe}_id{int(task_idx)}_{ts}"
        base_dir = Path(self.args["webshop_jobs_dir"]).expanduser().resolve()
        job_dir = base_dir / folder_name
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir

    @classmethod
    def _get_shared_text_env(cls, num_products: Optional[int] = 1000, label_path: str = "") -> Any:
        """Return a shared in-process text-mode WebShop environment.

        The heavy product/goal data is loaded once and reused across episodes.
        Between episodes the env session state is naturally reset by
        ``EvalWebshop.evaluate_env`` calling ``env.step(session, 'reset[]')``.
        Thread-safe: uses a class-level lock to prevent concurrent creation.
        """
        if cls._shared_text_env is not None:
            return cls._shared_text_env
        with cls._shared_text_env_lock:
            if cls._shared_text_env is not None:
                return cls._shared_text_env
            from webshop_text_env import WebshopTextEnv
            env = WebshopTextEnv(
                num_products=num_products,
                label_path=label_path,
            )
            env._ensure_init()  # eagerly init while holding the lock
            cls._shared_text_env = env
            return cls._shared_text_env

    def run_one_episode(
        self,
        task_name: str,
        memory_context: str,
        player_usage_totals: UsageTotals,
        stage: str,
        output_root: Optional[Path] = None,
    ) -> dict[str, Any]:
        session_name = str(task_name)
        if session_name.startswith("fixed_"):
            task_idx = int(session_name.split("_", 1)[1])
        else:
            task_idx = int(session_name)
            session_name = f"fixed_{task_idx}"

        difficulty = "unknown"
        if 0 <= task_idx < len(self.difficulties):
            difficulty = str(self.difficulties[task_idx])
        imports = _ensure_agentboard_runtime_imports(task_names=["webshop"])
        load_task = imports["load_task"]

        bridge_llm = AgentBoardLLMBridge(self.args, player_usage_totals, return_raw_text=True)
        log_path = _ensure_agentboard_log_dirs(
            str(Path(self.args.get("outputs_dir", "outputs_memory_v2")).expanduser().resolve())
        )
        max_steps = max(1, int(self.args.get("max_step_idx", 50) or 50))
        run_config = {
            "max_num_steps": max_steps,
            "baseline_dir": "/tmp",
            "log_path": log_path,
        }
        llm_config = {"name": "gpt"}
        agent_config = {
            "name": "VanillaAgent",
            "memory_size": 100,
            "need_goal": True,
            "init_prompt_path": "/data3/caiyishuo/gxy/code/AgentBoard-main/agentboard/prompts/VanillaAgent/webshop_vanilla.json",
            "check_actions": "check valid actions",
            "check_inventory": "inventory",
            "use_parser": _agentboard_use_parser(self.args),
        }
        env_config = {
            "name": "webshop",
            "web_url": self.web_url,
            "label_path": self.label_path,
            "start_idx": int(task_idx),
            "end_idx": int(task_idx) + 1,
            "max_step": max_steps,
            "init_prompt_path": agent_config["init_prompt_path"],
        }

        task = load_task("webshop", run_config, llm_config, agent_config, env_config, llm=bridge_llm)
        task.agentboard = _AgentBoardNoOpTaskLogger()
        _, task.difficulties = task.load_annotation(task.label_path)

        # Use in-process text-mode env instead of HTTP-based webshop_env.Webshop
        num_products = int(self.args.get("webshop_num_products") or 0) or None
        text_env = self._get_shared_text_env(num_products=num_products, label_path=self.label_path)
        task.env = text_env

        bridge_llm.set_episode_context(stage=stage, task_name=session_name, max_steps=max_steps)
        _append_memory_to_system_prompt(task.agent.init_prompt_dict, memory_context)
        if isinstance(getattr(task, "prompts", None), dict):
            _append_memory_to_system_prompt(task.prompts, memory_context)

        # Monkey-patch requests.head so that the hardcoded
        # ``requests.head('http://127.0.0.1:3000/failed')`` in
        # EvalWebshop.evaluate_env (line 144) does not crash in text mode.
        import requests as _requests_mod
        _orig_head = _requests_mod.head

        def _safe_head(url, **kw):
            if "127.0.0.1:3000" in str(url):
                class _FakeResp:
                    status_code = 200
                return _FakeResp()
            return _orig_head(url, **kw)

        _requests_mod.head = _safe_head
        try:
            task_reward, progress_rate, grounding_acc, score_change_record, steps = task.evaluate_env(session_name)
        except Exception as exc:
            raise
        finally:
            _requests_mod.head = _orig_head
        logged = task.agentboard.last_example if isinstance(task.agentboard, _AgentBoardNoOpTaskLogger) else {}
        trajectory = logged.get("trajectory", []) if isinstance(logged, dict) else []
        env_details = logged.get("env_details", {}) if isinstance(logged, dict) else {}
        llm_turns, reward_trace, score_trace = _extract_stepwise_trace_from_trajectory(
            trajectory=trajectory,
            call_records=bridge_llm.call_records,
            is_completed=bool(float(task_reward or 0.0) >= 1.0),
        )

        goal_text = str(env_details.get("goal", "") or "")
        if not goal_text:
            for entry in trajectory:
                if isinstance(entry, dict) and "Goal" in entry:
                    goal_text = str(entry.get("Goal", "") or "")
                    break

        final_score = float(progress_rate or 0.0)
        task_success = bool(float(task_reward or 0.0) >= 1.0)
        is_completed = bool(task_success)
        if task_success:
            termination_reason = "task_success"
        elif len(llm_turns) >= max_steps:
            termination_reason = "max_step_reached"
        else:
            termination_reason = "env_done"

        job_dir = self._build_job_dir(stage=stage, task_name=session_name, task_idx=task_idx)
        history_path = job_dir / "save_histories.json"
        history = {
            "dataset": "webshop",
            "task_idx": task_idx,
            "task_name": session_name,
            "difficulty": difficulty,
            "goal": goal_text,
            "stage": stage,
            "final_score": final_score,
            "is_completed": is_completed,
            "task_success": task_success,
            "termination_reason": termination_reason,
            "reward_trace": reward_trace,
            "score_trace": score_trace,
            "llm_turns": llm_turns,
            "webshop_task_reward": float(task_reward or 0.0),
            "webshop_progress_rate": float(progress_rate or 0.0),
            "webshop_grounding_acc": float(grounding_acc or 0.0),
            "webshop_score_change_record": score_change_record,
            "webshop_steps": int(steps or len(llm_turns) or 0),
        }
        history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

        return _finalize_episode_result({
            "task_idx": task_idx,
            "task_name": session_name,
            "variation_idx": 0,
            "stage": stage,
            "final_score": final_score,
            "is_completed": is_completed,
            "task_success": task_success,
            "termination_reason": termination_reason,
            "reward_trace": reward_trace,
            "score_trace": score_trace,
            "history": history,
            "history_files": [str(history_path.resolve())],
            "webshop_job_dir": str(job_dir.resolve()),
            "webshop_history_file": str(history_path.resolve()),
            "llm_turns": llm_turns,
            "task_description": goal_text,
            "max_variations": 1,
            "webshop_task_id": task_idx,
            "webshop_difficulty": difficulty,
        })


DEFAULT_HARBOR_MODEL_INFO = {"max_input_tokens": 131072, "max_output_tokens": 8192}
HARBOR_PATH = Path("/data3/caiyishuo/gxy/code/harbor")


class HarborAdapter:
    """Adapter for running terminal_bench and spider-dbt tasks via harbor CLI."""

    def __init__(self, args: dict[str, Any]) -> None:
        self.args = args
        self.dataset = args["dataset"]
        self._episode_counter = 0
        self.harbor_base_cmd = self._resolve_harbor_base_command()
        self.harbor_env_vars = self._build_harbor_env()

        if self.dataset == "terminal_bench":
            self.harbor_dataset_spec = args.get("harbor_dataset_version", "terminal-bench@2.0")
            self.harbor_use_path = False
        elif self.dataset == "spider_dbt":
            self.harbor_dataset_path = args.get(
                "harbor_dataset_path",
                "/data3/caiyishuo/gxy/code/harbor/datasets/spider2-dbt",
            )
            self.harbor_use_path = True
        else:
            raise ValueError(f"HarborAdapter does not support dataset: {self.dataset}")

        self.harbor_agent = args.get("harbor_agent", "terminus-2")
        self.harbor_env = args.get("harbor_env", "daytona")
        self.harbor_jobs_dir = args.get("harbor_jobs_dir", str(HARBOR_PATH / "jobs_bench"))
        self.model_info = args.get("harbor_model_info", DEFAULT_HARBOR_MODEL_INFO)

    def _resolve_harbor_base_command(self) -> list[str]:
        explicit_bin = self.args.get("harbor_bin")
        if explicit_bin:
            resolved = shutil.which(explicit_bin)
            if resolved:
                return [resolved]
            explicit_path = Path(explicit_bin).expanduser()
            if explicit_path.exists():
                return [str(explicit_path)]
            raise FileNotFoundError(f"harbor executable not found: {explicit_bin}")

        repo_venv_harbor = HARBOR_PATH / ".venv" / "bin" / "harbor"
        if repo_venv_harbor.exists():
            return [str(repo_venv_harbor)]

        module_entry = HARBOR_PATH / "src" / "harbor" / "cli" / "main.py"
        if module_entry.exists():
            return [sys.executable, "-m", "harbor.cli.main"]

        system_harbor = shutil.which("harbor")
        if system_harbor:
            return [system_harbor]

        raise FileNotFoundError(
            "harbor command not found. Please install harbor CLI or pass --harbor-bin."
        )

    def _build_harbor_env(self) -> dict[str, str]:
        env = os.environ.copy()
        if len(self.harbor_base_cmd) >= 3 and self.harbor_base_cmd[1:3] == ["-m", "harbor.cli.main"]:
            src_path = str(HARBOR_PATH / "src")
            old_pythonpath = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = src_path if not old_pythonpath else f"{src_path}:{old_pythonpath}"
        return env

    def run_one_episode(
        self,
        task_name: str,
        memory_context: str,
        player_usage_totals: UsageTotals,
        stage: str,
        output_root: Optional[Path] = None,
    ) -> dict[str, Any]:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        setting_name = _safe_name(str(self.args.get("memory_setting", "no_memory")))
        job_name = f"bench_{stage}_{setting_name}_{_safe_name(task_name)}_{ts}_{self._episode_counter}"
        self._episode_counter += 1

        command = self._build_command(task_name, memory_context, job_name, output_root)

        if self.args.get("verbose_progress", False):
            print(f"[harbor_run] stage={stage} task={task_name} job={job_name}")
            print(f"[harbor_cmd] {' '.join(shlex.quote(c) for c in command)}")

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self.args.get("harbor_timeout", 3600),
                cwd=str(HARBOR_PATH),
                env=self.harbor_env_vars,
            )
            if result.returncode != 0:
                logger.warning(
                    f"harbor run failed (rc={result.returncode}): {result.stderr[:2000]}"
                    f"harbor run failed (rc={proc.returncode}): {proc.stderr[:2000]}"
                )
                err_msg = proc.stderr.strip()[:2000] if proc.stderr else "harbor subprocess failed"
                return self._error_result(task_name, stage, f"harbor_rc_{proc.returncode}: {err_msg}")
        except subprocess.TimeoutExpired:
            logger.warning(f"harbor run timed out for task {task_name}")
            return self._error_result(task_name, stage, "timeout")
        except Exception as exc:
            logger.warning(f"harbor run exception: {exc}")
            return self._error_result(task_name, stage, str(exc))

        result = self._parse_result(task_name, job_name, stage)
        harbor_usage = result.get("harbor_player_usage", {})
        if isinstance(harbor_usage, dict) and harbor_usage:
            harbor_inc_usage = {
                "prompt_tokens": int(harbor_usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(harbor_usage.get("completion_tokens", 0) or 0),
                "cache_tokens": int(harbor_usage.get("cache_tokens", 0) or 0),
                "cost_usd": float(harbor_usage.get("cost_usd", 0.0) or 0.0),
                "api_call_count": max(len(result.get("llm_turns", [])), 1),
            }
            player_usage_totals.add(harbor_inc_usage)
            _record_api_usage_live(
                enabled=bool(self.args.get("api_usage_live_ledger", False)),
                api_key=self.args.get("player_api_key", ""),
                model=self.args.get("player_model", ""),
                usage=harbor_inc_usage,
                source=f"memory_bench_v5_live:player:{self.args.get('run_name', '')}",
                api_base=self.args.get("player_api_base", ""),
            )
        return result

    def _build_command(
        self,
        task_name: str,
        memory_context: str,
        job_name: str,
        output_root: Optional[Path],
    ) -> list[str]:
        command = list(self.harbor_base_cmd) + ["run"]

        if self.harbor_use_path:
            command.extend(["--path", self.harbor_dataset_path])
        else:
            command.extend(["--dataset", self.harbor_dataset_spec])

        command.extend([
            "--agent", self.harbor_agent,
            "--model", self.args["player_model"],
            "--agent-kwarg", f"api_base={self.args['player_api_base']}",
            "--agent-kwarg", f'llm_kwargs={{"api_key":"{self.args["player_api_key"]}"}}',
            "--agent-kwarg", f"model_info={json.dumps(self.model_info, separators=(',', ':'))}",
            "--agent-kwarg", f"max_turns={max(1, int(self.args.get('max_step_idx', 100)))}",
            "--env", self.harbor_env,
            "--task-name", task_name,
            "--n-tasks", "1",
            "--n-concurrent", "1",
            "--n-attempts", "1",
            "--jobs-dir", self.harbor_jobs_dir,
            "--job-name", job_name,
        ])

        timeout_multiplier = self.args.get("harbor_timeout_multiplier")
        if timeout_multiplier is not None:
            command.extend(["--timeout-multiplier", str(timeout_multiplier)])

        agent_timeout_multiplier = self.args.get("harbor_agent_timeout_multiplier")
        if agent_timeout_multiplier is not None:
            command.extend(["--agent-timeout-multiplier", str(agent_timeout_multiplier)])

        verifier_timeout_multiplier = self.args.get("harbor_verifier_timeout_multiplier")
        if verifier_timeout_multiplier is not None:
            command.extend(["--verifier-timeout-multiplier", str(verifier_timeout_multiplier)])

        agent_setup_timeout_multiplier = self.args.get("harbor_agent_setup_timeout_multiplier")
        if agent_setup_timeout_multiplier is not None:
            command.extend(["--agent-setup-timeout-multiplier", str(agent_setup_timeout_multiplier)])

        environment_build_timeout_multiplier = self.args.get("harbor_environment_build_timeout_multiplier")
        if environment_build_timeout_multiplier is not None:
            command.extend(["--environment-build-timeout-multiplier", str(environment_build_timeout_multiplier)])

        # Inject memory via agent-kwarg if memory_context is provided
        if memory_context.strip():
            memory_state_dir = output_root / "harbor_memory_inject" if output_root else Path(tempfile.mkdtemp())
            memory_state_dir.mkdir(parents=True, exist_ok=True)
            mem_state_path = memory_state_dir / f"{job_name}_memory_state.json"
            mem_state_payload = {
                "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat(),
                "current_memory": memory_context,
                "history": [],
                "usage_totals": {"prompt_tokens": 0, "completion_tokens": 0, "cache_tokens": 0, "cost_usd": 0.0},
            }
            mem_state_path.write_text(json.dumps(mem_state_payload, indent=2, ensure_ascii=False))

            command.extend([
                "--agent-kwarg", "memory_enabled=True",
                "--agent-kwarg", f"memory_state_path={mem_state_path}",
                "--agent-kwarg", (
                    "memory_prompt_header=You are continuing a multi-task run. "
                    "Use the prior memory below as guidance for strategy, pitfalls, and verification, "
                    "but always prioritize the current task requirements if there is any conflict."
                ),
            ])

        # Do NOT add --memory-enabled (harbor's internal memory is disabled)
        return command

    def _parse_result(self, task_name: str, job_name: str, stage: str) -> dict[str, Any]:
        job_dir = Path(self.harbor_jobs_dir) / job_name
        if not job_dir.exists():
            return self._error_result(task_name, stage, f"harbor job dir not found: {job_dir}")

        result_path = job_dir / "result.json"
        result_data: dict[str, Any] = {}
        if result_path.exists():
            try:
                result_data = json.loads(result_path.read_text())
            except Exception:
                pass

        # Find trial directory (should be exactly one)
        trial_dirs = [d for d in job_dir.iterdir() if d.is_dir() and d.name != "memory_logs"]
        trajectory_obj: dict[str, Any] = {}
        trial_name = ""
        reward = 0.0
        trial_error = ""

        for td in trial_dirs:
            traj_path = td / "agent" / "trajectory.json"
            result_trial_path = td / "result.json"
            trial_name = td.name

            if traj_path.exists():
                try:
                    trajectory_obj = json.loads(traj_path.read_text())
                except Exception:
                    pass

            if result_trial_path.exists():
                try:
                    trial_result = json.loads(result_trial_path.read_text())
                    vr = trial_result.get("verifier_result", {})
                    if isinstance(vr, dict):
                        rewards = vr.get("rewards", {})
                        reward = float(rewards.get("reward", 0.0)) if isinstance(rewards, dict) else 0.0
                    exc_info = trial_result.get("exception_info", {})
                    if isinstance(exc_info, dict):
                        exc_type = str(exc_info.get("exception_type", "")).strip()
                        exc_msg = str(exc_info.get("exception_message", "")).strip()
                        if exc_type or exc_msg:
                            trial_error = f"{exc_type}: {exc_msg}".strip(": ")
                except Exception:
                    pass
            break  # only process first trial

        final_metrics = trajectory_obj.get("final_metrics", {})
        player_prompt = final_metrics.get("total_prompt_tokens", 0) or 0
        player_completion = final_metrics.get("total_completion_tokens", 0) or 0
        player_cache = (
            final_metrics.get("total_cache_tokens", 0)
            or final_metrics.get("cache_read_tokens", 0)
            or 0
        )
        player_cost = final_metrics.get("total_cost_usd", 0.0) or 0.0

        # Build llm_turns from trajectory steps
        llm_turns: list[dict[str, Any]] = []
        max_step_idx = max(1, int(self.args.get("max_step_idx", 100)))
        for i, step in enumerate(trajectory_obj.get("steps", [])):
            if step.get("source") == "agent":
                if len(llm_turns) >= max_step_idx:
                    break
                action_text = str(step.get("message", step.get("content", "")) or "")
                llm_turns.append({
                    "step_idx": i,
                    "chosen_action": action_text[:1500],
                    "reward": 0.0,
                    "score": reward,
                    "is_completed": False,
                    "llm": {
                        "input": {},
                        "raw_response": action_text,
                        "model_output": {
                            "source": step.get("source", "agent"),
                            "message": step.get("message", step.get("content", "")),
                        },
                        "usage": _to_jsonable(step.get("metrics", {})),
                        "metrics": _to_jsonable(step.get("metrics", {})),
                        "selected_action": action_text[:1500],
                    },
                })

        payload = _finalize_episode_result({
            "task_idx": task_name,
            "task_name": task_name,
            "variation_idx": 0,
            "stage": stage,
            "final_score": reward,
            "is_completed": reward > 0,
            "reward_trace": [reward],
            "score_trace": [reward],
            "history": {},
            "history_files": [],
            "llm_turns": llm_turns,
            "task_description": f"Harbor task: {task_name}",
            "max_variations": 1,
            "harbor_job_dir": str(job_dir),
            "harbor_trial_name": trial_name,
            "harbor_agent_trajectory_path": str((job_dir / trial_name / "agent" / "trajectory.json").resolve()) if trial_name else "",
            "harbor_player_usage": {
                "prompt_tokens": player_prompt,
                "completion_tokens": player_completion,
                "cache_tokens": player_cache,
                "cost_usd": player_cost,
            },
        })
        if trial_error:
            payload["error"] = trial_error
        return payload

    @staticmethod
    def _error_result(task_name: str, stage: str, error: str) -> dict[str, Any]:
        return _finalize_episode_result({
            "task_idx": task_name,
            "task_name": task_name,
            "variation_idx": 0,
            "stage": stage,
            "final_score": 0.0,
            "is_completed": False,
            "reward_trace": [],
            "score_trace": [],
            "history": {},
            "history_files": [],
            "llm_turns": [],
            "task_description": f"Harbor task: {task_name} (error: {error})",
            "max_variations": 1,
            "harbor_job_dir": "",
            "harbor_trial_name": "",
            "harbor_player_usage": {},
            "error": error,
        })


class AIME2025Adapter:
    """Adapter for running OpenCompass AIME2025 tasks as sequential source tasks."""

    def __init__(self, args: dict[str, Any]) -> None:
        self.args = args
        self.dataset_name = "opencompass/AIME2025"
        self.config_name = args.get("aime_config", "AIME2025-I")
        self.split_name = args.get("aime_split", "train")

        try:
            from datasets import load_dataset  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "AIME2025 requires `datasets` package. Please install with: pip install datasets"
            ) from exc

        try:
            ds = load_dataset(self.dataset_name, self.config_name, split=self.split_name)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load {self.dataset_name}/{self.config_name} split={self.split_name}. "
                "If needed, run `huggingface-cli login` first."
            ) from exc

        self.records: list[dict[str, Any]] = [dict(row) for row in ds]
        self.task_idx = "aime2025"
        self.task_name = f"AIME2025-{self.config_name}"

    @staticmethod
    def _pick_text(row: dict[str, Any], keys: list[str]) -> str:
        for key in keys:
            value = row.get(key)
            if value is None:
                continue
            text = str(value).strip()
            if text:
                return text
        return ""

    @staticmethod
    def _normalize_answer(text: str) -> str:
        out = text.strip().lower()
        out = out.replace("$", "")
        out = out.replace(",", "")
        out = re.sub(r"\s+", "", out)
        return out

    @staticmethod
    def _extract_aime_answer(
        text: str,
        parsed: Optional[dict[str, Any]],
    ) -> tuple[str, str, list[dict[str, str]]]:
        _ = parsed
        stripped = text.strip()
        if not stripped:
            return "", "empty", []

        matches = list(re.finditer(r"(?is)<answer>\s*(.*?)\s*</answer>", stripped))
        if not matches:
            return "", "missing_tag_answer", []

        candidate_payload: list[dict[str, str]] = []
        for m in matches[-12:]:
            value = str(m.group(1)).strip()
            if value:
                candidate_payload.append({"value": value, "source": "tag_answer"})

        if not candidate_payload:
            return "", "missing_tag_answer", []

        return candidate_payload[-1]["value"], "tag_answer", candidate_payload

    def _resolve_index(self, task_name: str) -> int:
        raw = task_name.strip()
        if raw.isdigit() or (raw.startswith("-") and raw[1:].isdigit()):
            idx = int(raw)
        elif raw.startswith("aime-") and raw[5:].isdigit():
            idx = int(raw[5:])
        else:
            raise ValueError(
                f"AIME task id `{task_name}` is invalid. Use integer index such as 0,1,2..."
            )
        if idx < 0 or idx >= len(self.records):
            raise IndexError(f"AIME task index out of range: {idx}, total={len(self.records)}")
        return idx

    def run_one_episode(
        self,
        task_name: str,
        memory_context: str,
        player_usage_totals: UsageTotals,
        stage: str,
        output_root: Optional[Path] = None,
    ) -> dict[str, Any]:
        _ = output_root
        idx = self._resolve_index(task_name)
        row = self.records[idx]

        question = self._pick_text(row, ["question", "problem", "prompt", "input", "query"])
        if not question:
            question = json.dumps(row, ensure_ascii=False)
        gold_answer = self._pick_text(row, ["answer", "final_answer", "target", "label", "solution"])

        effective_system_prompt = "You are a careful math solver."
        if memory_context.strip():
            effective_system_prompt = f"{effective_system_prompt}\n\n{memory_context}"

        prompt = (
            "You are solving an AIME math problem."
            "Think step by step then provide the final answer."
            "The reasoning process and answer are enclosed within <think>...</think> and <answer>...</answer> tags, respectively, "
            "i.e., <think> reasoning process here </think><answer> answer here</answer>.\n"
            "Problem:\n"
            f"{question}\n"
        )

        player_input_prompt = (
            "[SYSTEM]\n"
            f"{effective_system_prompt}\n\n"
            "[USER]\n"
            f"{prompt}"
        )

        text, usage = _llm_call(
            model_name=self.args["player_model"],
            api_base=self.args["player_api_base"],
            api_key=self.args["player_api_key"],
            system_prompt=effective_system_prompt,
            user_prompt=prompt,
            temperature=self.args["player_temperature"],
            max_tokens=self.args["player_max_tokens"],
            timeout_seconds=self.args["llm_timeout_seconds"],
            max_retries=self.args["llm_max_retries"],
            retry_backoff_seconds=self.args["llm_retry_backoff_seconds"],
            verbose_progress=self.args["verbose_progress"],
            log_prefix="aime_player_llm",
        )
        player_usage_totals.add(usage)
        _record_api_usage_live(
            enabled=bool(self.args.get("api_usage_live_ledger", False)),
            api_key=self.args.get("player_api_key", ""),
            model=self.args.get("player_model", ""),
            usage=usage,
            source=f"memory_bench_v5_live:player:{self.args.get('run_name', '')}",
            api_base=self.args.get("player_api_base", ""),
        )

        parsed = _extract_json_block(text) or {}
        pred_answer, answer_parse_source, answer_candidates = self._extract_aime_answer(text, parsed)

        is_correct = False
        correctness_source = "mismatch"
        if gold_answer:
            is_correct = self._normalize_answer(pred_answer) == self._normalize_answer(gold_answer)
            if is_correct:
                correctness_source = f"match_{answer_parse_source}"
        score = 1.0 if is_correct else 0.0

        llm_turns = [{
            "step_idx": 0,
            "chosen_action": pred_answer,
            "reward": score,
            "score": score,
            "is_completed": is_correct,
            "llm": {
                "input": {
                    "system_prompt": effective_system_prompt,
                    "user_prompt": prompt,
                    "memory_context": memory_context,
                    "question": question,
                },
                "model_output": parsed,
                "raw_response": text,
                "usage": usage,
                "metrics": usage,
                "selected_action": pred_answer,
            },
        }]

        return _finalize_episode_result({
            "task_idx": f"aime-{idx}",
            "task_name": f"aime-{idx}",
            "variation_idx": 0,
            "stage": stage,
            "final_score": score,
            "is_completed": is_correct,
            "reward_trace": [score],
            "score_trace": [score],
            "history": {},
            "history_files": [],
            "llm_turns": llm_turns,
            "task_description": question[:2000],
            "aime_question": question,
            "player_input_prompt": player_input_prompt,
            "player_input_system_prompt": effective_system_prompt,
            "player_input_user_prompt": prompt,
            "max_variations": 1,
            "aime_config": self.config_name,
            "aime_split": self.split_name,
            "aime_gold_answer": gold_answer,
            "aime_pred_answer": pred_answer,
            "aime_answer_parse_source": answer_parse_source,
            "aime_answer_candidates": answer_candidates,
            "aime_correctness_source": correctness_source,
        })


def _build_task_query(result: dict[str, Any]) -> str:
    """Build a query string for memory retrieval from a task result."""
    return (
        f"Task: {result.get('task_name', '')}\n"
        f"Variation: {result.get('variation_idx', 0)}\n"
        f"Task description: {result.get('task_description', '')}\n"
    )


def _resolve_baseline_table_path(path: str) -> Path:
    raw = Path(path)
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
        if raw.is_dir():
            candidates.append(raw / "task_level.jsonl")
    else:
        cwd_candidate = (Path.cwd() / raw).resolve()
        script_candidate = (Path(__file__).resolve().parent / raw).resolve()
        candidates.extend([cwd_candidate, script_candidate])
        if cwd_candidate.is_dir():
            candidates.append(cwd_candidate / "task_level.jsonl")
        if script_candidate.is_dir():
            candidates.append(script_candidate / "task_level.jsonl")
        if raw.name == "task_level.jsonl":
            candidates.append((Path.cwd() / "outputs_memory_v2" / raw.parent / raw.name).resolve())
            candidates.append((Path(__file__).resolve().parent / "outputs_memory_v2" / raw.parent / raw.name).resolve())

    unique: list[Path] = []
    for item in candidates:
        if item not in unique:
            unique.append(item)
    for item in unique:
        if item.exists() and item.is_file():
            return item
    candidate_str = "\n".join(str(p) for p in unique)
    raise FileNotFoundError(
        "Baseline task table not found. Tried:\n"
        f"{candidate_str}\n"
        "Tip: run no_memory first, then pass its task_level.jsonl path via --baseline-task-table."
    )


def _load_baseline_map(path: Optional[str]) -> dict[str, float]:
    if not path:
        return {}
    p = _resolve_baseline_table_path(path)
    baseline: dict[str, float] = {}
    for line in p.read_text().splitlines():
        text = line.strip()
        if not text:
            continue
        row = json.loads(text)
        key = f"{row['task_idx']}:{row['variation_idx']}"
        baseline[key] = float(row["task_acc"])
    return baseline


def _model_usage_snapshot(model_wrapper: Any) -> dict[str, Any]:
    if not isinstance(model_wrapper, LiteLLMModelWrapper):
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cache_tokens": 0,
            "cost_usd": 0.0,
            "api_call_count": 0,
            "real_input_tokens": 0,
            "real_output_tokens": 0,
        }
    prompt_tokens = int(getattr(model_wrapper, "_total_prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(model_wrapper, "_total_completion_tokens", 0) or 0)
    cost_usd = float(getattr(model_wrapper, "_total_cost_usd", 0.0) or 0.0)
    api_call_count = int(getattr(model_wrapper, "_api_call_count", 0) or 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cache_tokens": 0,
        "cost_usd": cost_usd,
        "api_call_count": api_call_count,
        "real_input_tokens": prompt_tokens,
        "real_output_tokens": completion_tokens,
    }


def _usage_delta(after: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt_tokens": max(int(after.get("prompt_tokens", 0)) - int(before.get("prompt_tokens", 0)), 0),
        "completion_tokens": max(int(after.get("completion_tokens", 0)) - int(before.get("completion_tokens", 0)), 0),
        "cache_tokens": max(int(after.get("cache_tokens", 0)) - int(before.get("cache_tokens", 0)), 0),
        "cost_usd": max(float(after.get("cost_usd", 0.0)) - float(before.get("cost_usd", 0.0)), 0.0),
        "api_call_count": max(int(after.get("api_call_count", 0)) - int(before.get("api_call_count", 0)), 0),
        "real_input_tokens": max(int(after.get("real_input_tokens", 0)) - int(before.get("real_input_tokens", 0)), 0),
        "real_output_tokens": max(int(after.get("real_output_tokens", 0)) - int(before.get("real_output_tokens", 0)), 0),
    }


def _resolve_batch_memory_settings(args: dict[str, Any]) -> list[str]:
    excluded = set(args.get("exclude_memory_settings", []))
    raw_batch = args.get("batch_memory_settings")

    def _is_selectable(name: str, cfg: dict) -> bool:
        if not cfg.get("implemented", False):
            return False
        return name == "no_memory" or cfg.get("evolvelab", False) or cfg.get("skillrl", False)

    if raw_batch and raw_batch != ["all"]:
        candidates = [
            m
            for m in raw_batch
            if m in FRAMEWORK_REGISTRY
            and _is_selectable(m, FRAMEWORK_REGISTRY[m])
        ]
    else:
        candidates = [
            name
            for name, cfg in FRAMEWORK_REGISTRY.items()
            if _is_selectable(name, cfg)
        ]

    final_list = [m for m in candidates if m not in excluded]
    if not final_list:
        raise ValueError("No memory frameworks selected after applying include/exclude rules.")

    dataset_name = str(args.get("dataset", "")).strip().lower()
    require_baseline = bool(args.get("point_wise_build_data", False)) and dataset_name in {"babyai", "alfworld"}
    if require_baseline and "no_memory" not in final_list:
        logger.warning(
            "Point-wise %s requires no_memory baseline for correct label assignment; auto-inserting no_memory.",
            dataset_name,
        )
        final_list = ["no_memory"] + final_list

    if "no_memory" in final_list:
        final_list = ["no_memory"] + [m for m in final_list if m != "no_memory"]
    return final_list


def _resolve_runtime_memory_settings(memory_setting_raw: str) -> list[str]:
    raw = (memory_setting_raw or "").strip()
    if not raw:
        raw = "no_memory"

    candidates = _parse_str_list(raw)
    if not candidates:
        candidates = [raw]

    if len(candidates) == 1 and candidates[0] == "all":
        resolved = [
            name
            for name, cfg in FRAMEWORK_REGISTRY.items()
            if cfg.get("implemented", False) and (name == "no_memory" or cfg.get("evolvelab", False) or cfg.get("skillrl", False))
        ]
    else:
        resolved = []
        for item in candidates:
            if item not in FRAMEWORK_REGISTRY:
                raise ValueError(f"Unsupported memory_setting: {item}")
            cfg = FRAMEWORK_REGISTRY[item]
            if not cfg.get("implemented", False):
                raise ValueError(f"memory_setting not implemented: {item}")
            if item != "no_memory" and not cfg.get("evolvelab", False) and not cfg.get("skillrl", False):
                raise ValueError(f"memory_setting is not evolvelab-backed and not no_memory: {item}")
            if item not in resolved:
                resolved.append(item)

    if "no_memory" in resolved:
        resolved = ["no_memory"] + [m for m in resolved if m != "no_memory"]

    if not resolved:
        raise ValueError("No valid memory settings resolved from --memory_setting")
    return resolved


def _completion_tokens_label(
    player_completion_tokens: int,
    baseline_completion_tokens: int,
) -> str:
    token_delta = player_completion_tokens - baseline_completion_tokens
    if baseline_completion_tokens > 0:
        threshold = baseline_completion_tokens * 0.3
        if abs(token_delta) <= threshold:
            return "neutral"
        return "useful" if token_delta < 0 else "harmful"
    if token_delta < 0:
        return "useful"
    if token_delta > 0:
        return "harmful"
    return "neutral"


def _apply_pointwise_baseline_labels(
    records: list[dict[str, Any]],
    dataset: Optional[str] = None,
) -> None:
    baseline_by_task: dict[str, dict[str, Any]] = {}
    for row in records:
        if row.get("memory_setting") != "no_memory":
            continue
        task_name = str(row.get("task_name", ""))
        if not task_name or task_name in baseline_by_task:
            continue
        player_usage = row.get("token_usage", {}).get("player", {})
        baseline_by_task[task_name] = {
            "reward": float(row.get("reward", 0.0) or 0.0),
            "completion_tokens": int(player_usage.get("completion_tokens", 0) or 0),
        }

    for row in records:
        task_name = str(row.get("task_name", ""))
        if row.get("memory_setting") == "no_memory":
            row["reward_label"] = "baseline"
            row["completion_tokens_label"] = "baseline"
            row["overall_label"] = "baseline"
            continue

        baseline = baseline_by_task.get(task_name)
        if baseline is None:
            row["reward_label"] = "unknown"
            row["completion_tokens_label"] = "unknown"
            row["overall_label"] = "unknown"
            continue

        player_completion_tokens = int(
            row.get("token_usage", {}).get("player", {}).get("completion_tokens", 0) or 0
        )
        baseline_completion_tokens = int(baseline["completion_tokens"])
        completion_label = _completion_tokens_label(
            player_completion_tokens,
            baseline_completion_tokens,
        )
        row["completion_tokens_label"] = completion_label

        reward_val = float(row.get("reward", 0.0) or 0.0)
        baseline_reward = float(baseline["reward"])
        row_dataset = str(row.get("dataset", "")).lower()
        use_scienceworld_rule = (str(dataset or "").lower() == "scienceworld") or row_dataset == "scienceworld"
        use_binary_score_rule = row_dataset in {"alfworld", "babyai", "webshop"}

        if use_binary_score_rule:
            if reward_val > baseline_reward:
                row["reward_label"] = "useful"
                row["overall_label"] = "useful"
                continue
            if reward_val < baseline_reward:
                row["reward_label"] = "harmful"
                row["overall_label"] = "harmful"
                continue

            row["reward_label"] = "neutral"
            if baseline_reward == 0.0:
                row["overall_label"] = "neutral"
            elif completion_label == "useful":
                row["overall_label"] = "useful"
            elif completion_label == "harmful":
                row["overall_label"] = "harmful"
            elif completion_label == "neutral":
                row["overall_label"] = "neutral"
            else:
                row["overall_label"] = "unknown"
            continue

        if use_scienceworld_rule:
            reward_gap = reward_val - baseline_reward
            if reward_val == -100.0 and baseline_reward == -100.0:
                row["reward_label"] = "neutral"
                row["overall_label"] = "neutral"
                continue
            if reward_gap > 10.0:
                row["reward_label"] = "useful"
                row["overall_label"] = "useful"
                continue
            if reward_gap < -10.0:
                row["reward_label"] = "harmful"
                row["overall_label"] = "harmful"
                continue

            row["reward_label"] = "neutral"
            if completion_label == "useful":
                row["overall_label"] = "useful"
            elif completion_label == "harmful":
                row["overall_label"] = "harmful"
            elif completion_label == "neutral":
                row["overall_label"] = "neutral"
            else:
                row["overall_label"] = "unknown"
            continue

        if reward_val > baseline_reward:
            row["reward_label"] = "useful"
        elif reward_val == baseline_reward:
            row["reward_label"] = "neutral"
        else:
            row["reward_label"] = "harmful"

        reward_label = str(row.get("reward_label", ""))
        is_error_to_error = baseline_reward == 0.0 and reward_val == 0.0
        if reward_label == "useful":
            row["overall_label"] = "useful"
        elif reward_label == "harmful":
            row["overall_label"] = "harmful"
        elif reward_label == "neutral":
            if is_error_to_error:
                row["overall_label"] = "neutral"
            elif completion_label == "useful":
                row["overall_label"] = "useful"
            elif completion_label == "harmful":
                row["overall_label"] = "harmful"
            elif completion_label == "neutral":
                row["overall_label"] = "neutral"
            else:
                row["overall_label"] = "unknown"
        else:
            row["overall_label"] = "unknown"


def _compute_label_difference_ratio(
    records: list[dict[str, Any]],
    label_key: str,
) -> tuple[float, int, int]:
    grouped: dict[tuple[str, str], list[str]] = {}
    for row in records:
        setting = str(row.get("memory_setting", ""))
        if not setting or setting == "no_memory":
            continue
        task_name = str(row.get("task_name", ""))
        if not task_name:
            continue
        label = str(row.get(label_key, ""))
        grouped.setdefault((task_name, setting), []).append(label)

    total_groups = len(grouped)
    if total_groups == 0:
        return 0.0, 0, 0
    changed_groups = sum(1 for labels in grouped.values() if len(set(labels)) > 1)
    return changed_groups / total_groups, changed_groups, total_groups


def _compute_difference_metrics(records: list[dict[str, Any]], label_key: str) -> dict[str, Any]:
    ratio, changed, total = _compute_label_difference_ratio(records, label_key)
    return {
        f"{label_key}_difference": ratio,
        f"{label_key}_difference_groups": {
            "changed_groups": changed,
            "total_groups": total,
        },
    }


def _compute_label_counts(records: list[dict[str, Any]], label_key: str) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for row in records:
        counter[str(row.get(label_key, ""))] += 1
    return dict(counter)


def _compute_pointwise_token_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _to_int(value: Any) -> int:
        try:
            return int(value or 0)
        except Exception:
            return 0

    by_setting: dict[str, dict[str, int]] = {}
    totals = {
        "record_count": 0,
        "player_real_input_tokens": 0,
        "player_real_output_tokens": 0,
        "player_total_real_tokens": 0,
        "memory_real_input_tokens": 0,
        "memory_real_output_tokens": 0,
        "memory_total_real_tokens": 0,
        "total_real_tokens": 0,
        "total_tokens_player_memory_sum": 0,
    }

    for row in records:
        setting = str(row.get("memory_setting", "unknown") or "unknown")
        usage = row.get("token_usage", {})
        if not isinstance(usage, dict):
            usage = {}
        player = usage.get("player", {})
        if not isinstance(player, dict):
            player = {}
        memory = usage.get("memory", {})
        if not isinstance(memory, dict):
            memory = {}

        player_in = _to_int(player.get("real_input_tokens", player.get("prompt_tokens", 0)))
        player_out = _to_int(player.get("real_output_tokens", player.get("completion_tokens", 0)))
        memory_in = _to_int(memory.get("real_input_tokens", memory.get("prompt_tokens", 0)))
        memory_out = _to_int(memory.get("real_output_tokens", memory.get("completion_tokens", 0)))
        player_total = player_in + player_out
        memory_total = memory_in + memory_out
        total_real = player_total + memory_total

        bucket = by_setting.setdefault(
            setting,
            {
                "record_count": 0,
                "player_real_input_tokens": 0,
                "player_real_output_tokens": 0,
                "player_total_real_tokens": 0,
                "memory_real_input_tokens": 0,
                "memory_real_output_tokens": 0,
                "memory_total_real_tokens": 0,
                "total_real_tokens": 0,
                "total_tokens_player_memory_sum": 0,
            },
        )
        bucket["record_count"] += 1
        bucket["player_real_input_tokens"] += player_in
        bucket["player_real_output_tokens"] += player_out
        bucket["player_total_real_tokens"] += player_total
        bucket["memory_real_input_tokens"] += memory_in
        bucket["memory_real_output_tokens"] += memory_out
        bucket["memory_total_real_tokens"] += memory_total
        bucket["total_real_tokens"] += total_real
        bucket["total_tokens_player_memory_sum"] += _to_int(row.get("total_tokens_player_memory", 0))

        totals["record_count"] += 1
        totals["player_real_input_tokens"] += player_in
        totals["player_real_output_tokens"] += player_out
        totals["player_total_real_tokens"] += player_total
        totals["memory_real_input_tokens"] += memory_in
        totals["memory_real_output_tokens"] += memory_out
        totals["memory_total_real_tokens"] += memory_total
        totals["total_real_tokens"] += total_real
        totals["total_tokens_player_memory_sum"] += _to_int(row.get("total_tokens_player_memory", 0))

    return {
        "pointwise_token_usage_by_memory_setting": by_setting,
        "pointwise_token_usage_totals": totals,
    }


def _provide_memory_with_retry(
    args: dict[str, Any],
    provider: BaseMemoryProvider,
    request: MemoryRequest,
    log_prefix: str,
) -> MemoryResponse:
    return _retry_with_backoff(
        lambda: provider.provide_memory(request),
        max_retries=args["llm_max_retries"],
        retry_backoff_seconds=args["llm_retry_backoff_seconds"],
        verbose_progress=args.get("verbose_progress", False),
        log_prefix=log_prefix,
    )


# ── SkillRL embedding retrieval helpers ──────────────────────────────────

_SKILLRL_EMBEDDING_MODEL = None
_SKILLRL_EMBEDDING_CACHE: dict[str, dict] = {}   # keyed by skills_json_path


def _skillrl_get_embedding_model():
    """Lazy-load the local all-MiniLM-L6-v2 SentenceTransformer (same model as other memory settings)."""
    global _SKILLRL_EMBEDDING_MODEL
    if _SKILLRL_EMBEDDING_MODEL is not None:
        return _SKILLRL_EMBEDDING_MODEL

    from sentence_transformers import SentenceTransformer

    candidates = [
        Path("/data3/caiyishuo/gxy/code/ScienceWorld/storage/models/sentence-transformers_all-MiniLM-L6-v2"),
        Path(__file__).resolve().parent / "storage" / "models" / "sentence-transformers_all-MiniLM-L6-v2",
    ]
    model_path = "sentence-transformers/all-MiniLM-L6-v2"
    for c in candidates:
        if c.exists() and c.is_dir():
            model_path = str(c)
            break
    print(f"[skillrl] Loading embedding model: {model_path}", flush=True)
    _SKILLRL_EMBEDDING_MODEL = SentenceTransformer(model_path, device="cpu")
    return _SKILLRL_EMBEDDING_MODEL


def _skillrl_detect_task_type(task_name: str, dataset: str, skills_data: dict) -> Optional[str]:
    """Detect task category from task_name for type-filtered retrieval.

    Returns a key in task_specific_skills (or query_type_skills) dict,
    or None if no match is found (falls back to global ranking).
    """
    tn = task_name.lower()
    task_specific = skills_data.get("task_specific_skills", skills_data.get("query_type_skills", {}))

    if dataset == "alfworld":
        _PREFIX_TO_CAT = [
            ("pick_clean_then_place", "clean"),
            ("pick_heat_then_place", "heat"),
            ("pick_cool_then_place", "cool"),
            ("look_at_obj_in_light", "look_at_obj_in_light"),
            ("pick_two_obj_and_place", "pick_and_place"),
            ("pick_and_place_with_movable", "pick_and_place"),
            ("pick_and_place_simple", "pick_and_place"),
            ("pick_and_place", "pick_and_place"),
        ]
        for prefix, cat in _PREFIX_TO_CAT:
            if tn.startswith(prefix):
                if cat in task_specific:
                    return cat
                # look_at_obj_in_light tasks with "examine" goal may map to examine category
                if cat == "look_at_obj_in_light" and "examine" in task_specific:
                    return "examine"
                break
    elif dataset == "webshop":
        # For webshop, fall back to global ranking (no prefix-based detection)
        pass

    return None


def _skillrl_skill_to_text(skill: dict) -> str:
    parts = []
    for field in ("title", "principle", "when_to_apply"):
        val = (skill.get(field) or "").strip()
        if val:
            parts.append(val)
    return ". ".join(parts)


def _skillrl_compute_embeddings(skills_json_path: str) -> dict:
    """Pre-compute and cache normalised embeddings for every skill in the JSON file."""
    if skills_json_path in _SKILLRL_EMBEDDING_CACHE:
        return _SKILLRL_EMBEDDING_CACHE[skills_json_path]

    import numpy as np

    with open(skills_json_path, "r") as f:
        skills_data = json.load(f)

    general_items = [("general", None, s) for s in skills_data.get("general_skills", [])]
    task_items = [
        ("task_specific", ttype, s)
        for ttype, slist in skills_data.get("task_specific_skills", skills_data.get("query_type_skills", {})).items()
        for s in slist
    ]
    all_items = general_items + task_items
    texts = [_skillrl_skill_to_text(item[2]) for item in all_items]

    model = _skillrl_get_embedding_model()
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)

    cache_entry = {
        "items": all_items,
        "embeddings": embeddings,
        "n_general": len(general_items),
        "skills_data": skills_data,
    }
    _SKILLRL_EMBEDDING_CACHE[skills_json_path] = cache_entry
    print(
        f"[skillrl] Cached embeddings for {len(all_items)} skills "
        f"({len(general_items)} general + {len(task_items)} task-specific) from {skills_json_path}",
        flush=True,
    )
    return cache_entry


def _skillrl_format_one_memory(
    general_skill: Optional[dict],
    task_skill: Optional[dict],
    mistake: Optional[dict],
) -> str:
    """Format a single skillrl memory item (one general + one task-specific + one mistake)."""
    sections = []
    if general_skill:
        title = general_skill.get("title", "")
        principle = general_skill.get("principle", "")
        sections.append(f"### General Principle\n- **{title}**: {principle}")
    if task_skill:
        title = task_skill.get("title", "")
        principle = task_skill.get("principle", "")
        when = task_skill.get("when_to_apply", "")
        lines = [f"### Task-Relevant Skill\n- **{title}**: {principle}"]
        if when:
            lines.append(f"  _Apply when: {when}_")
        sections.append("\n".join(lines))
    if mistake:
        desc = mistake.get("description", "")
        fix = mistake.get("how_to_avoid", "")
        if desc:
            lines = ["### Mistake to Avoid"]
            lines.append(f"- **Don't**: {desc}")
            if fix:
                lines.append(f"  **Instead**: {fix}")
            sections.append("\n".join(lines))
    return "\n\n".join(sections) if sections else ""


def _skillrl_retrieve_top_k(
    task_description: str,
    skills_json_path: str,
    top_k: int = 3,
    task_name: str = "",
    dataset: str = "",
) -> list[MemoryItem]:
    """
    Embedding-based skill retrieval à la SkillRL.

    Returns *top_k* MemoryItems.  The i-th item contains the i-th ranked
    general skill, the i-th ranked task-specific skill, and one common mistake.

    For task-specific skills, if ``task_name`` and ``dataset`` are provided the
    function first detects the task category from the task_name and **only**
    ranks skills belonging to that category.  General skills are always ranked
    across all categories (unchanged).
    """
    import numpy as np

    cache = _skillrl_compute_embeddings(skills_json_path)
    model = _skillrl_get_embedding_model()

    query_emb = model.encode(
        [task_description],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )[0]

    sims = cache["embeddings"] @ query_emb
    n_general = cache["n_general"]

    # --- General skills: global ranking (unchanged) ---
    general_sims = sims[:n_general]
    general_ranked_idx = np.argsort(general_sims)[::-1]

    # --- Task-specific skills: type-filtered ranking ---
    detected_type = _skillrl_detect_task_type(task_name, dataset, cache["skills_data"]) if task_name else None

    task_items = cache["items"][n_general:]  # list of ("task_specific", ttype, skill_dict)
    task_sims_all = sims[n_general:]

    if detected_type is not None:
        # Build indices of task skills belonging to the detected category
        filtered_indices = [i for i, item in enumerate(task_items) if item[1] == detected_type]
        if not filtered_indices:
            # Fallback: if no skills in detected category, use all
            filtered_indices = list(range(len(task_items)))
        filtered_sims = np.array([float(task_sims_all[i]) for i in filtered_indices])
        filtered_ranked = np.argsort(filtered_sims)[::-1]
        # Map back to original task_items indices
        task_ranked_idx = [filtered_indices[j] for j in filtered_ranked]
        task_sims = task_sims_all
        print(
            f"[skillrl] Type-filtered retrieval: task_name={task_name!r} -> "
            f"category={detected_type!r} ({len(filtered_indices)} skills in category)",
            flush=True,
        )
    else:
        # Fallback: global ranking across all task-specific categories
        task_sims = task_sims_all
        task_ranked_idx = list(np.argsort(task_sims)[::-1])

    all_mistakes = cache["skills_data"].get("common_mistakes", [])

    items: list[MemoryItem] = []
    for rank in range(top_k):
        g_skill = cache["items"][int(general_ranked_idx[rank])][2] if rank < len(general_ranked_idx) else None
        t_idx = task_ranked_idx[rank] if rank < len(task_ranked_idx) else None
        t_skill = task_items[t_idx][2] if t_idx is not None else None
        g_sim = float(general_sims[int(general_ranked_idx[rank])]) if g_skill else 0.0
        t_sim = float(task_sims[t_idx]) if t_idx is not None else 0.0
        avg_sim = (g_sim + t_sim) / 2.0
        mistake = all_mistakes[rank] if rank < len(all_mistakes) else None

        content = _skillrl_format_one_memory(g_skill, t_skill, mistake)
        items.append(MemoryItem(
            id=f"skillrl_rank{rank+1}",
            content=content,
            metadata={
                "rank": rank + 1,
                "general_skill_id": (g_skill or {}).get("skill_id", ""),
                "general_skill_title": (g_skill or {}).get("title", ""),
                "general_sim": round(g_sim, 4),
                "task_skill_id": (t_skill or {}).get("skill_id", ""),
                "task_skill_title": (t_skill or {}).get("title", ""),
                "task_skill_category": detected_type or "global",
                "task_sim": round(t_sim, 4),
            },
            score=round(avg_sim, 4),
            type=MemoryItemType.TEXT,
        ))
    return items


# ─────────────────────────────────────────────────────────────────────────


def _run_pointwise_unit(
    args: dict[str, Any],
    memory_setting: str,
    framework_idx: int,
    src_item: Any,
    task_idx: int,
    top_k: int,
    output_root: Path,
) -> list[dict[str, Any]]:
    framework_cfg = FRAMEWORK_REGISTRY[memory_setting]
    framework_args = copy.deepcopy(args)
    framework_args["memory_setting"] = memory_setting
    framework_args["forced_provider_top_k"] = top_k
    framework_args["use_frozen_memory_pool"] = True

    is_aime = args["dataset"] == "aime2025"
    is_scienceworld = args["dataset"] == "scienceworld"
    is_harbor = args["dataset"] in ("terminal_bench", "spider_dbt")
    is_alfworld = args["dataset"] == "alfworld"
    is_babyai = args["dataset"] == "babyai"
    is_webshop = args["dataset"] == "webshop"
    src_item_label = str(src_item)
    sw_variation_idx = 0
    aw_task_idx = 0
    ba_task_idx = 0
    ws_task_name = ""

    if is_aime:
        adapter: Any = AIME2025Adapter(framework_args)
    elif is_scienceworld:
        sw_args = copy.deepcopy(framework_args)
        if isinstance(src_item, dict):
            sw_args["task_num"] = int(src_item.get("task_num", sw_args.get("task_num", 0)))
            sw_variation_idx = int(src_item.get("variation_idx", 0))
            src_item_label = (
                f"t{int(sw_args['task_num'])}"
                f"v{sw_variation_idx}"
                f"_{_safe_name(str(src_item.get('task_name', '')))}"
            )
        adapter = ScienceWorldAdapter(sw_args)
    elif is_alfworld:
        adapter = AlfworldAdapter(framework_args)
        if isinstance(src_item, dict):
            aw_task_idx = int(src_item.get("task_idx", 0))
            src_item_label = f"awid{aw_task_idx}_{_safe_name(str(src_item.get('task_name', '')))}"
        else:
            aw_task_idx = int(src_item)
            src_item_label = f"awid{aw_task_idx}"
    elif is_babyai:
        adapter = BabyAIAdapter(framework_args)
        if isinstance(src_item, dict):
            ba_task_idx = int(src_item.get("task_idx", 0))
            level_id = int(src_item.get("level_id", -1))
            src_item_label = f"lv{level_id}_idx{ba_task_idx}"
        else:
            level_id = int(src_item)
            try:
                ba_task_idx = list(args.get("babyai_level_ids", [])).index(level_id)
            except ValueError:
                ba_task_idx = 0
            src_item_label = f"lv{level_id}_idx{ba_task_idx}"
    elif is_webshop:
        adapter = WebshopAdapter(framework_args)
        ws_task_name = str(src_item)
        src_item_label = _safe_name(ws_task_name)
    elif is_harbor:
        adapter = HarborAdapter(framework_args)
    else:
        raise ValueError(f"point-wise build mode does not support dataset={args['dataset']}")

    framework_root = (
        output_root
        / f"framework_{_safe_name(memory_setting)}"
        / f"task_{task_idx}_{_safe_name(src_item_label)}"
    )
    framework_root.mkdir(parents=True, exist_ok=True)

    provider: Optional[BaseMemoryProvider] = None
    model_wrapper: Any = None
    is_skillrl = memory_setting == "skillrl"
    if not is_skillrl and memory_setting != "no_memory":
        provider = _load_evolvelab_provider(framework_args, framework_root)
        if provider is None:
            return []
        model_wrapper = provider.config.get("model") if hasattr(provider, "config") else None

    if is_aime:
        task_query = _build_aime_query(adapter, str(src_item))
    elif is_scienceworld:
        sw_task_desc = _normalize_task_description(
            getattr(adapter.env, "get_task_description", lambda: "")(),
            fallback=f"{adapter.task_name} variation {sw_variation_idx}",
        )
        task_query = (
            f"Task: {adapter.task_name}\n"
            f"Variation: {sw_variation_idx}\n"
            "Dataset: scienceworld\n"
            f"Task description: {sw_task_desc}\n"
        )
    elif is_alfworld:
        selected_meta = adapter.task_catalog[aw_task_idx]
        aw_task_name = selected_meta.get("task_name", f"alfworld-{aw_task_idx}")
        aw_prompt_task_desc = adapter.get_prompt_task_description(aw_task_idx)
        aw_task_desc = _normalize_task_description(
            aw_prompt_task_desc,
            fallback=str(aw_task_name),
        )
        task_query = (
            f"Task: {aw_task_name}\n"
            f"Task id: {aw_task_idx}\n"
            "Dataset: alfworld\n"
            f"Task description: {aw_task_desc}\n"
        )
    elif is_babyai:
        selected_meta = adapter.task_catalog[ba_task_idx]
        ba_task_name = selected_meta.get("task_name", f"babyai-{ba_task_idx}")
        ba_task_desc = _normalize_task_description(
            selected_meta.get("subgoals", []),
            fallback=str(ba_task_name),
        )
        task_query = (
            f"Task: {ba_task_name}\n"
            f"Level id: {selected_meta.get('game_level', -1)}\n"
            "Dataset: babyai\n"
            f"Task description: {ba_task_desc}\n"
        )
    elif is_webshop:
        ws_task_desc = _normalize_task_description(
            ws_task_name,
            fallback=f"WebShop task {ws_task_name}",
        )
        task_query = (
            f"Task: {ws_task_name}\n"
            "Dataset: webshop\n"
            f"Task description: {ws_task_desc}\n"
        )
    elif is_harbor:
        hb_task_desc = _normalize_task_description(
            src_item,
            fallback=f"Harbor task {src_item}",
        )
        task_query = (
            f"Task: {src_item}\n"
            f"Dataset: {args['dataset']}\n"
            f"Task description: {hb_task_desc}\n"
        )

    if bool(args.get("verbose_progress", False)) and is_alfworld:
        print(
            f"[pointwise_task_query] dataset=alfworld task_idx={aw_task_idx}\n{task_query}",
            flush=True,
        )

    def _make_eval_adapter() -> Any:
        if is_aime:
            return AIME2025Adapter(copy.deepcopy(framework_args))
        if is_scienceworld:
            local_args = copy.deepcopy(framework_args)
            if isinstance(src_item, dict):
                local_args["task_num"] = int(src_item.get("task_num", local_args.get("task_num", 0)))
            return ScienceWorldAdapter(local_args)
        if is_alfworld:
            return AlfworldAdapter(copy.deepcopy(framework_args))
        if is_babyai:
            return BabyAIAdapter(copy.deepcopy(framework_args))
        if is_webshop:
            return WebshopAdapter(copy.deepcopy(framework_args))
        if is_harbor:
            return HarborAdapter(copy.deepcopy(framework_args))
        raise ValueError(f"Unsupported dataset for point-wise adapter creation: {args['dataset']}")

    memory_before = _model_usage_snapshot(model_wrapper)
    response: Optional[MemoryResponse] = None
    skillrl_items: list[MemoryItem] = []
    if is_skillrl:
        # ── SkillRL path: embedding retrieval from skills JSON ──
        skillrl_root = Path(
            args.get("frozen_memory_storage_root_skillrl")
            or DEFAULT_FROZEN_MEMORY_STORAGE_ROOT_SKILLRL
        )
        dataset_name = args["dataset"]
        skills_json = skillrl_root / dataset_name / "claude_style_skills.json"
        if not skills_json.exists():
            logger.warning("[skillrl] skills JSON not found: %s", skills_json)
            return []
        # Extract task_description from task_query for embedding query
        _td_match = re.search(r"Task description:\s*(.+)", task_query)
        skillrl_query = _td_match.group(1).strip() if _td_match else task_query
        # Resolve task_name for type-filtered retrieval
        _skillrl_task_name = ""
        if isinstance(src_item, dict):
            _skillrl_task_name = str(src_item.get("task_name", ""))
        skillrl_items = _skillrl_retrieve_top_k(
            task_description=skillrl_query,
            skills_json_path=str(skills_json),
            top_k=top_k,
            task_name=_skillrl_task_name,
            dataset=dataset_name,
        )
        if bool(args.get("verbose_progress", False)):
            print(
                f"[skillrl_retrieve] dataset={dataset_name} query={skillrl_query!r}\n"
                f"  returned {len(skillrl_items)} items: "
                + ", ".join(
                    f"rank{it.metadata.get('rank','')} "
                    f"g={it.metadata.get('general_skill_title','')} "
                    f"t={it.metadata.get('task_skill_title','')}"
                    for it in skillrl_items
                ),
                flush=True,
            )
    elif provider is not None:
        request = MemoryRequest(
            query=task_query,
            context="",
            status=MemoryStatus.BEGIN,
        )
        response = _provide_memory_with_retry(
            framework_args,
            provider,
            request,
            log_prefix=f"pointwise_memory_{memory_setting}_{src_item}",
        )
    memory_after = _model_usage_snapshot(model_wrapper)
    memory_retrieval_usage = _usage_delta(memory_after, memory_before)

    if is_skillrl:
        memory_items = skillrl_items
    else:
        memory_items = response.memories if response and response.memories else []
    if memory_setting == "no_memory":
        ranked_items: list[Optional[MemoryItem]] = [None]
    else:
        ranked_items = list(memory_items[:top_k])
        if len(ranked_items) < top_k:
            ranked_items.extend([None] * (top_k - len(ranked_items)))

    def _build_one_record(rank_idx: int, selected_item: Optional[MemoryItem]) -> dict[str, Any]:
        selected_items = [selected_item] if selected_item is not None else []
        memory_context = _build_wrapped_memory_context(framework_cfg, selected_items)
        eval_adapter = _make_eval_adapter()

        player_usage = UsageTotals()
        if is_aime:
            eval_result = eval_adapter.run_one_episode(
                task_name=str(src_item),
                memory_context=memory_context,
                player_usage_totals=player_usage,
                stage="evaluation",
                output_root=framework_root,
            )
        elif is_scienceworld:
            eval_result = eval_adapter.run_one_episode(
                variation_idx=sw_variation_idx,
                memory_context=memory_context,
                player_usage_totals=player_usage,
                stage="pointwise",
            )
        elif is_alfworld:
            eval_result = eval_adapter.run_one_episode(
                task_idx=aw_task_idx,
                memory_context=memory_context,
                player_usage_totals=player_usage,
                stage="pointwise",
            )
        elif is_babyai:
            eval_result = eval_adapter.run_one_episode(
                task_idx=ba_task_idx,
                memory_context=memory_context,
                player_usage_totals=player_usage,
                stage="pointwise",
            )
        elif is_webshop:
            eval_result = eval_adapter.run_one_episode(
                task_name=ws_task_name,
                memory_context=memory_context,
                player_usage_totals=player_usage,
                stage="pointwise",
                output_root=framework_root,
            )
        else:
            retry_attempt = 0
            max_retries = max(0, int(args.get("daytona_quota_max_retries", 20)))
            wait_seconds = max(1.0, float(args.get("daytona_quota_wait_seconds", 30.0)))
            while True:
                eval_result = eval_adapter.run_one_episode(
                    task_name=str(src_item),
                    memory_context=memory_context,
                    player_usage_totals=player_usage,
                    stage="pointwise",
                    output_root=framework_root,
                )
                error_text = str(eval_result.get("error", "") or "")
                is_daytona_quota_error = (
                    str(args.get("harbor_env", "")).strip().lower() == "daytona"
                    and ("Total disk limit exceeded" in error_text or "Failed to create sandbox" in error_text)
                )
                if not is_daytona_quota_error:
                    break
                if retry_attempt >= max_retries:
                    logger.warning(
                        "point-wise task %s still failed with Daytona quota error after %d retries; keep last result.",
                        src_item,
                        retry_attempt,
                    )
                    break
                retry_attempt += 1
                logger.warning(
                    "point-wise task %s hit Daytona quota error; retry %d/%d after %.1fs wait.",
                    src_item,
                    retry_attempt,
                    max_retries,
                    wait_seconds,
                )
                time.sleep(wait_seconds)

        eval_result = _finalize_episode_result(eval_result)

        player_payload = player_usage.to_payload()
        total_cost_usd = float(player_payload["cost_usd"]) + float(memory_retrieval_usage["cost_usd"])
        total_input_tokens = int(player_payload["real_input_tokens"]) + int(memory_retrieval_usage["real_input_tokens"])
        total_output_tokens = int(player_payload["real_output_tokens"]) + int(memory_retrieval_usage["real_output_tokens"])
        total_tokens_player_memory = (
            int(player_payload["prompt_tokens"])
            + int(player_payload["completion_tokens"])
            + int(memory_retrieval_usage["prompt_tokens"])
            + int(memory_retrieval_usage["completion_tokens"])
        )

        selected_content = ""
        selected_type = ""
        selected_id = ""
        selected_score = None
        if selected_item is not None:
            selected_content = (
                selected_item.content
                if isinstance(selected_item.content, str)
                else json.dumps(selected_item.content, ensure_ascii=False)
            )
            selected_type = (
                selected_item.type.value
                if hasattr(selected_item, "type") and hasattr(selected_item.type, "value")
                else str(getattr(selected_item, "type", ""))
            )
            selected_id = str(getattr(selected_item, "id", ""))
            selected_score = getattr(selected_item, "score", None)

        return {
            "cell_id": args["cell_id"],
            "dataset": args["dataset"],
            "aime_config": args.get("aime_config"),
            "aime_split": args.get("aime_split"),
            "task_idx": eval_result.get("task_idx"),
            "task_name": eval_result.get("task_name"),
            "memory_setting": memory_setting,
            "retrieval_top_k": (0 if memory_setting == "no_memory" else top_k),
            "selected_rank": rank_idx,
            "selected_memory_id": selected_id,
            "selected_memory_type": selected_type,
            "selected_memory_score": selected_score,
            "selected_memory_content": selected_content,
            "memory_context": memory_context,
            "is_padding_memory": selected_item is None,
            "reward": eval_result.get("final_score", 0.0),
            "is_completed": bool(eval_result.get("is_completed", False)),
            "utility": [
                {"name": "is_completed", "value": bool(eval_result.get("is_completed", False))},
                {"name": "reward", "value": float(eval_result.get("final_score", 0.0) or 0.0)},
                {"name": "total_cost_usd", "value": total_cost_usd},
                {"name": "total_real_input_tokens", "value": total_input_tokens},
                {"name": "total_real_output_tokens", "value": total_output_tokens},
                {"name": "total_tokens_player_memory", "value": total_tokens_player_memory},
            ],
            "total_tokens_player_memory": total_tokens_player_memory,
            "token_usage": {
                "player": player_payload,
                "memory": memory_retrieval_usage,
                "total_cost_usd": total_cost_usd,
                "total_real_input_tokens": total_input_tokens,
                "total_real_output_tokens": total_output_tokens,
            },
            "aime_gold_answer": (eval_result.get("aime_gold_answer", "") if is_aime else ""),
            "question": (
                eval_result.get("aime_question", "")
                if is_aime
                else eval_result.get("task_name", str(src_item))
            ),
            "player_input_prompt": eval_result.get("player_input_prompt", ""),
            "player_input_system_prompt": eval_result.get("player_input_system_prompt", ""),
            "player_input_user_prompt": eval_result.get("player_input_user_prompt", ""),
            "aime_pred_answer": (eval_result.get("aime_pred_answer", "") if is_aime else ""),
            "aime_answer_parse_source": (eval_result.get("aime_answer_parse_source", "") if is_aime else ""),
            "aime_answer_candidates": (eval_result.get("aime_answer_candidates", []) if is_aime else []),
            "aime_correctness_source": (eval_result.get("aime_correctness_source", "mismatch") if is_aime else ""),
            "harbor_job_dir": eval_result.get("harbor_job_dir", ""),
            "harbor_trial_name": eval_result.get("harbor_trial_name", ""),
            "scienceworld_job_dir": eval_result.get("scienceworld_job_dir", ""),
            "scienceworld_history_file": eval_result.get("scienceworld_history_file", ""),
            "variation_idx": eval_result.get("variation_idx", None),
            "error": eval_result.get("error", ""),
            "llm_turns": eval_result.get("llm_turns", []),
            "task_description": _normalize_task_description(eval_result.get("task_description", "")),
            "framework_index": framework_idx,
            "task_index": task_idx,
        }

    records: list[dict[str, Any]] = []
    cell_workers = max(1, int(args.get("num_workers", 1)))
    if args.get("dataset") in ("alfworld", "babyai"):
        cell_workers = 1
    if cell_workers <= 1 or len(ranked_items) <= 1:
        for rank_idx, selected_item in enumerate(ranked_items, start=1):
            records.append(_build_one_record(rank_idx, selected_item))
    else:
        with ThreadPoolExecutor(max_workers=min(cell_workers, len(ranked_items))) as rank_executor:
            rank_futures = {
                rank_executor.submit(_build_one_record, rank_idx, selected_item): rank_idx
                for rank_idx, selected_item in enumerate(ranked_items, start=1)
            }
            for fut in as_completed(rank_futures):
                records.append(fut.result())

    records.sort(key=lambda row: int(row.get("selected_rank", 0)))
    return records


def _sample_scienceworld_pointwise_items(args: dict[str, Any]) -> list[dict[str, Any]]:
    from scienceworld import ScienceWorldEnv

    rng_seed_raw = args.get("sw_pointwise_random_seed")
    rng_seed = int(args.get("seed", 0) if rng_seed_raw is None else rng_seed_raw)
    rng = random.Random(rng_seed)

    env = ScienceWorldEnv("", args["jar_path"], envStepLimit=args["env_step_limit"])
    task_names = env.get_task_names()
    core_task_count = max(1, int(args.get("sw_pointwise_core_task_count", 30) or 30))
    core_task_count = min(core_task_count, len(task_names))

    task_variations: list[dict[str, Any]] = []
    simplification_str = str(args.get("simplification_str", ""))
    for task_num in range(core_task_count):
        task_name = str(task_names[task_num])
        env.load(task_name, 0, simplification_str)
        max_variations = int(env.get_max_variations(task_name))
        task_variations.append({
            "task_num": int(task_num),
            "task_name": task_name,
            "max_variations": max_variations,
        })

    if not task_variations:
        raise ValueError("No ScienceWorld point-wise candidates were found.")

    sample_size = max(1, int(args.get("sw_pointwise_sample_size", 15) or 15))
    sample_size = min(sample_size, len(task_variations))
    selected_tasks = rng.sample(task_variations, sample_size)
    selected: list[dict[str, Any]] = []
    for item in selected_tasks:
        max_variations = max(1, int(item.get("max_variations", 1)))
        variation_idx = rng.randrange(max_variations)
        selected.append({
            "task_num": int(item["task_num"]),
            "task_name": str(item["task_name"]),
            "variation_idx": int(variation_idx),
        })
    return selected


def _sample_alfworld_pointwise_items(
    args: dict[str, Any],
    excluded_task_ids: list[int],
) -> list[dict[str, Any]]:
    rng_seed_raw = args.get("aw_pointwise_random_seed")
    rng_seed = int(args.get("seed", 0) if rng_seed_raw is None else rng_seed_raw)
    rng = random.Random(rng_seed)

    adapter = AlfworldAdapter(args)
    total_tasks = len(adapter.task_catalog)
    excluded = {int(x) for x in excluded_task_ids}
    candidates = [idx for idx in range(total_tasks) if idx not in excluded]
    if not candidates:
        raise ValueError("No ALFWorld point-wise candidates remain after excluding source task ids.")

    sample_size = max(1, int(args.get("aw_pointwise_sample_size", 15) or 15))
    sample_size = min(sample_size, len(candidates))
    selected_ids = rng.sample(candidates, sample_size)

    selected: list[dict[str, Any]] = []
    for idx in selected_ids:
        row = adapter.task_catalog[idx]
        selected.append({
            "task_idx": int(idx),
            "task_name": str(row.get("task_name", f"task_{idx}")),
        })
    return selected


def _sample_babyai_pointwise_level_ids(
    args: dict[str, Any],
    candidate_level_ids: list[int],
    excluded_level_ids: list[int],
) -> list[int]:
    rng_seed_raw = args.get("babyai_pointwise_random_seed")
    rng_seed = int(args.get("seed", 0) if rng_seed_raw is None else rng_seed_raw)
    rng = random.Random(rng_seed)

    candidates = [int(x) for x in candidate_level_ids]
    excluded = {int(x) for x in excluded_level_ids}
    remaining = [x for x in candidates if x not in excluded]
    if not remaining:
        raise ValueError("No BabyAI point-wise candidates remain after excluding source level ids.")

    sample_size = max(1, int(args.get("babyai_pointwise_sample_size", 15) or 15))
    sample_size = min(sample_size, len(remaining))
    return [int(x) for x in rng.sample(remaining, sample_size)]


def _sample_webshop_pointwise_task_ids(
    args: dict[str, Any],
    candidate_task_ids: list[int],
    excluded_task_ids: list[int],
) -> list[int]:
    rng_seed_raw = args.get("webshop_pointwise_random_seed")
    rng_seed = int(args.get("seed", 0) if rng_seed_raw is None else rng_seed_raw)
    rng = random.Random(rng_seed)

    candidates = [int(x) for x in candidate_task_ids]
    excluded = {int(x) for x in excluded_task_ids}
    remaining = [x for x in candidates if x not in excluded]
    if not remaining:
        raise ValueError("No WebShop point-wise candidates remain after excluding source task ids.")

    sample_size = max(1, int(args.get("webshop_pointwise_sample_size", 15) or 15))
    sample_size = min(sample_size, len(remaining))
    return [int(x) for x in rng.sample(remaining, sample_size)]


def _normalize_task_description(value: Any, fallback: str = "", max_chars: int = 4000) -> str:
    def _unwrap_text_like(obj: Any) -> str:
        if isinstance(obj, str):
            return obj.strip()
        if isinstance(obj, (list, tuple)):
            for item in obj:
                s = _unwrap_text_like(item)
                if s:
                    return s
            return ""
        if isinstance(obj, dict):
            for key in ("goal", "task_description", "description", "text"):
                if key in obj:
                    s = _unwrap_text_like(obj.get(key))
                    if s:
                        return s
            return ""
        if obj is None:
            return ""
        return str(obj).strip()

    text = ""
    if isinstance(value, list):
        parts = [str(x).strip() for x in value if str(x).strip()]
        text = "; ".join(parts)
    elif isinstance(value, dict):
        try:
            text = json.dumps(value, ensure_ascii=False)
        except Exception:
            text = str(value)
    elif value is not None:
        text = str(value).strip()

    if not text:
        text = str(fallback or "").strip()

    text = text.strip()
    if text and text[0] in "([{" and text[-1] in ")]}":
        try:
            parsed = ast.literal_eval(text)
            parsed_text = _unwrap_text_like(parsed)
            if parsed_text:
                text = parsed_text
        except Exception:
            pass

    full_tuple_match = re.match(r"^\(\s*([\'\"])\s*(.*?)\s*\1\s*,\s*\)$", text)
    if full_tuple_match:
        text = full_tuple_match.group(2).strip()

    tail_tuple_match = re.match(r"^(.*?)\s*[\'\"]\s*,\s*\)$", text)
    if tail_tuple_match:
        text = tail_tuple_match.group(1).strip()

    wrapped_quote_match = re.match(r"^([\'\"])(.*)\1$", text)
    if wrapped_quote_match:
        text = wrapped_quote_match.group(2).strip()

    if not text:
        text = "N/A"
    return text[:max_chars]


def _build_aime_query(adapter: AIME2025Adapter, task_name: str) -> str:
    idx = adapter._resolve_index(task_name)
    row = adapter.records[idx]
    question = adapter._pick_text(row, ["question", "problem", "prompt", "input", "query"])
    if not question:
        question = json.dumps(row, ensure_ascii=False)
    return (
        f"Task: aime-{idx}\n"
        f"Dataset: aime2025\n"
        f"Config: {adapter.config_name}\n"
        f"Split: {adapter.split_name}\n"
        f"Task description: {question[:4000]}\n"
    )


def _build_wrapped_memory_context(
    framework_cfg: dict[str, Any],
    selected_items: list[MemoryItem],
) -> str:
    guidance = _build_memory_guidance_from_items(selected_items)
    if not guidance:
        return ""
    header = framework_cfg.get("player_memory_header", "")
    if header:
        guidance = f"{header}\n\n{guidance}"
    return _wrap_memory_guidance(guidance)


def _run_pointwise_build_data(args: dict[str, Any]) -> None:
    if args["dataset"] not in ("aime2025", "scienceworld", "terminal_bench", "spider_dbt", "alfworld", "babyai", "webshop"):
        raise ValueError("point-wise build mode currently supports dataset in {aime2025, scienceworld, terminal_bench, spider_dbt, alfworld, babyai, webshop}")

    memory_settings = _resolve_batch_memory_settings(args)
    top_k = max(1, int(args.get("pointwise_top_k", 3)))
    if args["dataset"] == "scienceworld":
        src_items = args.get("sw_pointwise_items", [])
    elif args["dataset"] == "alfworld":
        src_items = args.get("aw_pointwise_items", [])
    elif args["dataset"] == "babyai":
        src_items = [
            {"task_idx": i, "level_id": int(level_id)}
            for i, level_id in enumerate(args.get("babyai_level_ids", []))
        ]
    elif args["dataset"] == "webshop":
        src_items = [str(x) for x in args.get("src_tasks", [])]
    else:
        src_items = args["src_tasks"]

    output_root = Path(args["outputs_dir"]).resolve() / args["run_name"]
    output_root.mkdir(parents=True, exist_ok=True)
    point_wise_path = output_root / args.get("pointwise_output_file", "point_wise.jsonl")
    if point_wise_path.suffix.lower() != ".jsonl":
        point_wise_path = point_wise_path.with_suffix(".jsonl")
    point_wise_summary_path = point_wise_path.with_suffix(".summary.json")
    point_wise_partial_path = point_wise_path.with_name(f"{point_wise_path.stem}.partial.jsonl")
    point_wise_progress_path = point_wise_path.with_name(f"{point_wise_path.stem}.progress.json")

    def _pointwise_record_key(row: dict[str, Any]) -> tuple[str, str, int]:
        return (
            str(row.get("memory_setting", "")),
            str(row.get("task_name", row.get("question", ""))),
            int(row.get("selected_rank", 0) or 0),
        )

    def _pointwise_expected_keys(
        memory_setting: str,
        src_item: Any,
        expected_units: int,
    ) -> set[tuple[str, str, int]]:
        if args["dataset"] == "webshop":
            task_name = str(src_item)
            if not task_name.startswith("fixed_"):
                task_name = f"fixed_{int(task_name)}"
        elif args["dataset"] == "alfworld" and isinstance(src_item, dict):
            task_name = str(src_item.get("task_name", ""))
        elif args["dataset"] == "babyai" and isinstance(src_item, dict):
            task_name = str(src_item.get("task_name", ""))
        else:
            task_name = str(src_item)
        return {(memory_setting, task_name, rank_idx) for rank_idx in range(1, expected_units + 1)}

    records: list[dict[str, Any]] = []
    existing_records = _load_jsonl_rows(point_wise_partial_path, "point_wise_partial_jsonl")
    seen_record_keys: set[tuple[str, str, int]] = set()
    for row in existing_records:
        key = _pointwise_record_key(row)
        if key in seen_record_keys:
            continue
        records.append(row)
        seen_record_keys.add(key)
    if records:
        print(
            f"Resume point-wise partial: loaded {len(records)} records from {point_wise_partial_path}",
            flush=True,
        )
    total_units = 0
    for setting in memory_settings:
        total_units += len(src_items) * (1 if setting == "no_memory" else top_k)
    finished_units = 0
    resumed_units = 0
    produced_units = 0
    started_at = time.time()
    _print_progress("point-wise planned=0/0 produced=0", 0, total_units, started_at)
    units: list[tuple[int, str, int, Any]] = []
    for framework_idx, memory_setting in enumerate(memory_settings):
        for task_idx, src_item in enumerate(src_items):
            units.append((framework_idx, memory_setting, task_idx, src_item))

    for framework_idx, memory_setting, task_idx, src_item in units:
        expected_units = 1 if memory_setting == "no_memory" else top_k
        expected_keys = _pointwise_expected_keys(memory_setting, src_item, expected_units)
        if expected_keys and expected_keys.issubset(seen_record_keys):
            resumed_units += expected_units
            produced_units += expected_units
            finished_units += expected_units
            _print_progress(
                f"point-wise planned={finished_units}/{total_units} produced={produced_units} resumed={resumed_units}",
                finished_units,
                total_units,
                started_at,
            )
            continue
        try:
            unit_records = _run_pointwise_unit(
                args=args,
                memory_setting=memory_setting,
                framework_idx=framework_idx,
                src_item=src_item,
                task_idx=task_idx,
                top_k=top_k,
                output_root=output_root,
            )
        except Exception as exc:
            logger.warning(f"point-wise unit failed framework={memory_setting} task={src_item}: {exc}")
            unit_records = []
        new_records: list[dict[str, Any]] = []
        for row in unit_records:
            key = _pointwise_record_key(row)
            if key in seen_record_keys:
                continue
            records.append(row)
            new_records.append(row)
            seen_record_keys.add(key)
        if new_records:
            _append_jsonl_rows(point_wise_partial_path, new_records, "point_wise_partial_jsonl")
        produced_units += len(new_records)
        finished_units += expected_units
        if len(new_records) != expected_units:
            logger.warning(
                "point-wise unit produced %d/%d rows: framework=%s task=%s",
                len(new_records),
                expected_units,
                memory_setting,
                src_item,
            )
        _safe_write_json(
            point_wise_progress_path,
            {
                "run_name": args.get("run_name", ""),
                "dataset": args.get("dataset", ""),
                "partial_path": str(point_wise_partial_path),
                "final_path": str(point_wise_path),
                "total_units": total_units,
                "finished_units": finished_units,
                "produced_units": produced_units,
                "resumed_units": resumed_units,
                "record_count": len(records),
                "last_memory_setting": memory_setting,
                "last_task_index": task_idx,
                "last_task": str(src_item),
                "updated_at": datetime.now().isoformat(),
            },
            "point_wise_progress",
        )
        _print_progress(
            f"point-wise planned={finished_units}/{total_units} produced={produced_units} resumed={resumed_units}",
            finished_units,
            total_units,
            started_at,
        )

    records.sort(key=lambda r: (int(r.get("framework_index", 0)), int(r.get("task_index", 0)), int(r.get("selected_rank", 0))))
    for row in records:
        row.pop("framework_index", None)
        row.pop("task_index", None)

    _apply_pointwise_baseline_labels(records, dataset=args.get("dataset"))
    reward_metrics = _compute_difference_metrics(records, "reward_label")
    completion_metrics = _compute_difference_metrics(records, "completion_tokens_label")
    overall_metrics = _compute_difference_metrics(records, "overall_label")
    reward_counts = _compute_label_counts(records, "reward_label")
    completion_counts = _compute_label_counts(records, "completion_tokens_label")
    overall_counts = _compute_label_counts(records, "overall_label")
    token_summary = _compute_pointwise_token_summary(records)
    run_duration_seconds = time.time() - started_at

    point_wise_summary_payload = {
        "record_count": len(records),
        **reward_metrics,
        **completion_metrics,
        **overall_metrics,
        "reward_label_counts": reward_counts,
        "completion_tokens_label_counts": completion_counts,
        "overall_label_counts": overall_counts,
        **token_summary,
        "run_duration_seconds": round(run_duration_seconds, 3),
        "run_duration_hms": _format_duration(run_duration_seconds),
        "completion-tokens_label_difference": completion_metrics["completion_tokens_label_difference"],
        "pointwise_incremental": {
            "enabled": True,
            "partial_path": str(point_wise_partial_path),
            "progress_path": str(point_wise_progress_path),
            "resumed_units": resumed_units,
            "produced_units": produced_units,
            "total_units": total_units,
        },
    }
    if args["dataset"] == "scienceworld":
        point_wise_summary_payload["scienceworld_pointwise_sampling"] = {
            "core_task_count": int(args.get("sw_pointwise_core_task_count", 30)),
            "sample_size": len(src_items),
            "random_seed": int(args.get("seed", 0) if args.get("sw_pointwise_random_seed") is None else args.get("sw_pointwise_random_seed")),
            "sampled_items": src_items,
        }
    elif args["dataset"] == "alfworld":
        point_wise_summary_payload["alfworld_pointwise_sampling"] = {
            "sample_size": len(src_items),
            "random_seed": int(args.get("seed", 0) if args.get("aw_pointwise_random_seed") is None else args.get("aw_pointwise_random_seed")),
            "excluded_task_ids": [int(x) for x in args.get("aw_pointwise_exclude_task_ids", [])],
            "sampled_items": src_items,
        }
    elif args["dataset"] == "babyai":
        point_wise_summary_payload["babyai_pointwise_sampling"] = {
            "sample_size": len(src_items),
            "random_seed": int(args.get("seed", 0) if args.get("babyai_pointwise_random_seed") is None else args.get("babyai_pointwise_random_seed")),
            "excluded_level_ids": [int(x) for x in args.get("babyai_pointwise_exclude_level_ids", [])],
            "sampled_items": src_items,
        }
    elif args["dataset"] == "webshop":
        point_wise_summary_payload["webshop_pointwise_sampling"] = {
            "sample_size": len(src_items),
            "random_seed": int(args.get("seed", 0) if args.get("webshop_pointwise_random_seed") is None else args.get("webshop_pointwise_random_seed")),
            "excluded_task_ids": [int(x) for x in args.get("webshop_pointwise_exclude_task_ids", [])],
            "sampled_items": src_items,
        }

    _safe_write_jsonl(
        point_wise_path,
        records,
        "point_wise_jsonl",
    )
    _safe_write_json(
        point_wise_summary_path,
        point_wise_summary_payload,
        "point_wise_summary",
    )
    _safe_write_json(
        point_wise_progress_path,
        {
            "run_name": args.get("run_name", ""),
            "dataset": args.get("dataset", ""),
            "partial_path": str(point_wise_partial_path),
            "final_path": str(point_wise_path),
            "summary_path": str(point_wise_summary_path),
            "total_units": total_units,
            "finished_units": total_units,
            "produced_units": produced_units,
            "resumed_units": resumed_units,
            "record_count": len(records),
            "status": "completed",
            "updated_at": datetime.now().isoformat(),
        },
        "point_wise_progress",
    )
    print(f"Point-wise output: {point_wise_path}", flush=True)
    print(f"Point-wise summary: {point_wise_summary_path}", flush=True)
    print(f"Point-wise partial: {point_wise_partial_path}", flush=True)
    print(f"Point-wise rows: {len(records)}", flush=True)


def _run_benchmark(args: dict[str, Any]) -> None:
    framework_cfg = FRAMEWORK_REGISTRY[args["memory_setting"]]
    if not framework_cfg.get("implemented", False):
        raise NotImplementedError(
            f"memory_setting={args['memory_setting']} is registered but not implemented yet."
        )

    is_scienceworld = args["dataset"] == "scienceworld"
    is_alfworld = args["dataset"] == "alfworld"
    is_babyai = args["dataset"] == "babyai"
    is_webshop = args["dataset"] == "webshop"
    is_harbor = args["dataset"] in ("terminal_bench", "spider_dbt")
    is_aime = args["dataset"] == "aime2025"
    is_scienceworld_sequential = is_scienceworld and bool(args.get("sequential_scienceworld_tasks", False))
    is_alfworld_sequential = is_alfworld and bool(args.get("sequential_alfworld_tasks", False))
    is_babyai_sequential = is_babyai and bool(args.get("sequential_babyai_tasks", False))
    is_webshop_sequential = is_webshop and bool(args.get("sequential_webshop_tasks", False))
    is_harbor_sequential = is_harbor and bool(args.get("sequential_harbor_tasks", False))
    run_started_at = time.time()

    random.seed(args["seed"])
    output_root = Path(args["outputs_dir"]).resolve() / args["run_name"]
    output_root.mkdir(parents=True, exist_ok=True)
    memory_logs_dir = output_root / "memory_logs"
    memory_logs_dir.mkdir(parents=True, exist_ok=True)

    memory_state_path = output_root / "memory_state.json"
    aggregate_path = output_root / "trajectory.memory-augmented.jsonl"
    summary_path = output_root / "summary.json"
    state_level_path = output_root / "state_level.json"
    task_level_path = output_root / "task_level.jsonl"
    source_level_path = output_root / "source_trajectories.jsonl"

    baseline_map = _load_baseline_map(args.get("baseline_task_table"))

    # --- Adapter creation ---
    adapter: Any = None
    if is_scienceworld:
        if is_scienceworld_sequential:
            src_items = args.get("sw_src_tasks", [])
            eval_items = []
            print("Mode: sequential_scienceworld_tasks=True", flush=True)
            print(
                "Source tasks (task_num:variation_idx): "
                + ", ".join(f"{int(it['task_num'])}:{int(it['variation_idx'])}" for it in src_items),
                flush=True,
            )
            print("Eval tasks: [] (run source tasks sequentially with memory updates)", flush=True)
        else:
            adapter = ScienceWorldAdapter(args)
            src_items = args["src_variations"]
            eval_items = args["eval_variations"]
            print(f"Task: {adapter.task_idx} {adapter.task_name}", flush=True)
            print(f"Source variations: {src_items}", flush=True)
            print(f"Eval variations: {eval_items}", flush=True)
    elif is_alfworld:
        adapter = AlfworldAdapter(args)
        src_items = args.get("aw_src_tasks", [])
        eval_items = []
        print("Mode: sequential_alfworld_tasks=True", flush=True)
        print(f"ALFWorld total tasks available: {len(adapter.task_catalog)}", flush=True)
        print(f"Source task ids: {src_items}", flush=True)
        print("Eval tasks: [] (run source tasks sequentially with memory updates)", flush=True)
    elif is_babyai:
        adapter = BabyAIAdapter(args)
        src_items = list(range(len(adapter.task_catalog)))
        eval_items = []
        print("Mode: sequential_babyai_tasks=True", flush=True)
        print(f"BabyAI total tasks available: {len(adapter.task_catalog)}", flush=True)
        print(f"BabyAI level ids: {args.get('babyai_level_ids', [])}", flush=True)
        print("Eval tasks: [] (run source tasks sequentially with memory updates)", flush=True)
    elif is_webshop:
        adapter = WebshopAdapter(args)
        src_items = args.get("src_tasks", [])
        eval_items = []
        print("Mode: sequential_webshop_tasks=True", flush=True)
        print(f"WebShop source task ids: {src_items}", flush=True)
        print("Eval tasks: [] (run source tasks sequentially with memory updates)", flush=True)
    elif is_aime:
        adapter = AIME2025Adapter(args)
        src_items = args["src_tasks"]
        eval_items = []
        print(f"Dataset: {args['dataset']} ({args['aime_config']}/{args['aime_split']})", flush=True)
        print(f"Source tasks: {src_items}", flush=True)
        print("Eval tasks: [] (AIME uses source-only sequential memory updates)", flush=True)
    elif is_harbor:
        adapter = HarborAdapter(args)
        src_items = args["src_tasks"]
        eval_items = args["eval_tasks"]
        print(f"Dataset: {args['dataset']}", flush=True)
        print(f"Source tasks: {src_items}", flush=True)
        if is_harbor_sequential:
            print("Mode: sequential_harbor_tasks=True", flush=True)
            print("Eval tasks: [] (run src_tasks sequentially with memory updates)", flush=True)
        else:
            print(f"Eval tasks: {eval_items}", flush=True)
    else:
        raise NotImplementedError(f"dataset={args['dataset']} is not supported.")

    if is_scienceworld_sequential:
        total_units = len(src_items)
    elif is_alfworld_sequential:
        total_units = len(src_items)
    elif is_babyai_sequential:
        total_units = len(src_items)
    elif is_webshop_sequential:
        total_units = len(src_items)
    elif is_harbor_sequential:
        total_units = len(src_items)
    elif is_aime:
        total_units = len(src_items)
    else:
        total_units = len(eval_items) + (0 if args["memory_setting"] == "no_memory" else len(src_items))
    finished_units = 0
    started_at = time.time()
    print(f"[progress] total units={total_units} (formation+evaluation)", flush=True)

    # --- Load EvolveLab provider ---
    provider: Optional[BaseMemoryProvider] = None
    provider_init_error = ""
    if framework_cfg.get("evolvelab", False):
        try:
            provider = _load_evolvelab_provider(args, output_root)
        except Exception as exc:
            provider = None
            provider_init_error = str(exc)
            logger.warning(
                "EvolveLab provider initialization failed for setting=%s; "
                "continue without provider. error=%s",
                args.get("memory_setting", ""),
                exc,
            )

    player_usage_totals = UsageTotals()
    memory_usage_totals = UsageTotals()
    embedding_usage_totals = UsageTotals()
    memory_state: dict[str, Any] = {
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "framework": args["memory_setting"],
        "embedding_model": args["retrieval_model"],
        "memory_pool": [],
        "memory_pool_trace": [],
        "memory_evolution": [],
        "usage_totals": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cache_tokens": 0,
            "cost_usd": 0.0,
            "api_call_count": 0,
        },
    }

    source_records: list[dict[str, Any]] = []
    eval_records: list[dict[str, Any]] = []

    # ========== FORMATION + EVALUATION ==========
    if is_scienceworld_sequential:
        for task_order, sw_item in enumerate(src_items):
            task_num = int(sw_item["task_num"])
            variation_idx = int(sw_item["variation_idx"])
            sw_args = copy.deepcopy(args)
            sw_args["task_num"] = task_num
            sw_adapter = ScienceWorldAdapter(sw_args)
            task_label = f"task{task_num}:{sw_adapter.task_name}/var{variation_idx}"

            _print_task_start_progress(
                stage="sequential",
                task_name=task_label,
                done=finished_units,
                total=total_units,
                started_at=started_at,
            )

            retrieval_scores: list[float] = []
            memory_context = ""
            memory_items: list[MemoryItem] = []
            memory_retrieval_usage = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cache_tokens": 0,
                "cost_usd": 0.0,
                "api_call_count": 0,
                "real_input_tokens": 0,
                "real_output_tokens": 0,
            }

            if provider is not None and task_order > 0:
                sw_task_desc = _normalize_task_description(
                    sw_adapter.env.get_task_description(),
                    fallback=f"{sw_adapter.task_name} variation {variation_idx}",
                )
                query = (
                    f"Task: {sw_adapter.task_name}\n"
                    f"Variation: {variation_idx}\n"
                    "Dataset: scienceworld\n"
                    f"Task description: {sw_task_desc}\n"
                )
                model_wrapper = provider.config.get("model") if hasattr(provider, "config") else None
                memory_before = _model_usage_snapshot(model_wrapper)
                try:
                    request = MemoryRequest(
                        query=query,
                        context="",
                        status=MemoryStatus.BEGIN,
                    )
                    response = _provide_memory_with_retry(
                        args,
                        provider,
                        request,
                        log_prefix=f"sequential_memory_task{task_num}_var{variation_idx}",
                    )
                    guidance = _build_memory_guidance_from_response(response)
                    memory_items = response.memories if response and response.memories else []
                    retrieval_scores = _compute_retrieval_scores(
                        args,
                        memory_items,
                        query,
                        embedding_usage_totals,
                    )
                    if guidance:
                        header = framework_cfg.get("player_memory_header", "")
                        if header:
                            guidance = f"{header}\n\n{guidance}"
                        memory_context = _wrap_memory_guidance(guidance)
                except Exception as exc:
                    logger.warning(f"provide_memory exception for task={task_num}, var={variation_idx}: {exc}")
                    memory_context = ""
                    retrieval_scores = []
                memory_after = _model_usage_snapshot(model_wrapper)
                memory_retrieval_usage = _usage_delta(memory_after, memory_before)

            eval_result = sw_adapter.run_one_episode(
                variation_idx=variation_idx,
                memory_context=memory_context,
                player_usage_totals=player_usage_totals,
                stage="sequential",
            )
            eval_result = _finalize_episode_result(eval_result)
            eval_result["dataset"] = args["dataset"]
            source_records.append(eval_result)

            key = f"{eval_result['task_idx']}:{eval_result['variation_idx']}"
            baseline_task_acc = (
                eval_result["final_score"]
                if args["memory_setting"] == "no_memory"
                else baseline_map.get(key)
            )

            retrieved_memory_texts = [
                (item.content if isinstance(item.content, str) else json.dumps(item.content, ensure_ascii=False))
                for item in memory_items
            ]
            retrieved_memory_types = [
                (
                    item.type.value
                    if hasattr(item, "type") and hasattr(item.type, "value")
                    else (str(item.type) if hasattr(item, "type") and item.type else args["memory_setting"])
                )
                for item in memory_items
            ]

            task_row: dict[str, Any] = {
                "cell_id": args["cell_id"],
                "dataset": args["dataset"],
                "task_idx": eval_result["task_idx"],
                "task_name": eval_result["task_name"],
                "variation_idx": eval_result["variation_idx"],
                "A": args["memory_model"],
                "B": args["player_model"],
                "retrieval_model": args["retrieval_model"],
                "embedding_model": args["retrieval_model"],
                "S": args["memory_setting"],
                "sequential_order": task_order,
                "retrieved_memory": retrieved_memory_texts,
                "retrieved_memory_types": retrieved_memory_types,
                "retrieval_scores": retrieval_scores,
                "memory_context": memory_context,
                "memory_retrieval_usage": memory_retrieval_usage,
                "task_acc": eval_result["final_score"],
                "baseline_task_acc": baseline_task_acc,
                "reward_trace": eval_result["reward_trace"],
                "score_trace": eval_result["score_trace"],
                "is_completed": eval_result["is_completed"],
                "trajectory_ref": eval_result.get("history_files", []),
                "trajectory": eval_result.get("history", {}),
                "llm_turns": eval_result["llm_turns"],
                "error": eval_result.get("error", ""),
            }
            eval_records.append(task_row)

            if provider is not None:
                task_query = _build_task_query(eval_result)
                traj_data = _episode_result_to_trajectory_data(eval_result, task_query)
                source_item_label = f"task{task_num}:var{variation_idx}"
                try:
                    success, msg = provider.take_in_memory(traj_data)
                    event = {
                        "index": len(memory_state["memory_evolution"]) + 1,
                        "timestamp": datetime.now().isoformat(),
                        "framework": args["memory_setting"],
                        "source_item": source_item_label,
                        "take_in_success": success,
                        "take_in_message": msg,
                        "final_score": eval_result.get("final_score", 0.0),
                    }
                    if success and hasattr(provider, "_items") and getattr(provider, "_items"):
                        try:
                            ingested_content = str(getattr(provider._items[-1], "content", ""))
                            event["take_in_message_full"] = ingested_content
                            event["take_in_message_preview"] = ingested_content[:500]
                            event["take_in_message_length"] = len(ingested_content)
                        except Exception:
                            pass
                    memory_state["memory_evolution"].append(event)
                    memory_state["updated_at"] = datetime.now().isoformat()
                    if success:
                        logger.info(f"Memory ingested for sequential ScienceWorld {source_item_label}: {msg}")
                    else:
                        logger.warning(f"Memory ingestion failed for sequential ScienceWorld {source_item_label}: {msg}")
                except Exception as exc:
                    logger.warning(f"take_in_memory exception for sequential ScienceWorld {source_item_label}: {exc}")
                    memory_state["memory_evolution"].append({
                        "index": len(memory_state["memory_evolution"]) + 1,
                        "timestamp": datetime.now().isoformat(),
                        "framework": args["memory_setting"],
                        "source_item": source_item_label,
                        "take_in_success": False,
                        "take_in_message": str(exc),
                    })
                snapshot = _collect_memory_pool_snapshot(provider)
                memory_state["memory_pool"] = snapshot
                memory_state["memory_pool_trace"].append({
                    "index": len(memory_state["memory_pool_trace"]) + 1,
                    "timestamp": datetime.now().isoformat(),
                    "source_item": source_item_label,
                    "memory_pool_size": len(snapshot),
                    "memory_pool": snapshot,
                })

            finished_units += 1
            _print_progress("sequential", finished_units, total_units, started_at)
    elif is_alfworld_sequential:
        for task_order, src_item in enumerate(src_items):
            task_idx = int(src_item)
            task_label = f"alfworld_task_{task_idx}"
            _print_task_start_progress(
                stage="sequential",
                task_name=task_label,
                done=finished_units,
                total=total_units,
                started_at=started_at,
            )

            retrieval_scores: list[float] = []
            memory_context = ""
            memory_items: list[MemoryItem] = []
            memory_retrieval_usage = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cache_tokens": 0,
                "cost_usd": 0.0,
                "api_call_count": 0,
                "real_input_tokens": 0,
                "real_output_tokens": 0,
            }

            if provider is not None and task_order > 0:
                selected = adapter.task_catalog[task_idx]
                aw_task_desc = _normalize_task_description(
                    selected.get("subgoals", []),
                    fallback=str(selected.get("task_name", task_label)),
                )
                query = (
                    f"Task: {task_label}\n"
                    "Dataset: alfworld\n"
                    f"Task description: {aw_task_desc}\n"
                )
                model_wrapper = provider.config.get("model") if hasattr(provider, "config") else None
                memory_before = _model_usage_snapshot(model_wrapper)
                try:
                    request = MemoryRequest(
                        query=query,
                        context="",
                        status=MemoryStatus.BEGIN,
                    )
                    response = _provide_memory_with_retry(
                        args,
                        provider,
                        request,
                        log_prefix=f"sequential_memory_alfworld_{task_idx}",
                    )
                    guidance = _build_memory_guidance_from_response(response)
                    memory_items = response.memories if response and response.memories else []
                    retrieval_scores = _compute_retrieval_scores(
                        args,
                        memory_items,
                        query,
                        embedding_usage_totals,
                    )
                    if guidance:
                        header = framework_cfg.get("player_memory_header", "")
                        if header:
                            guidance = f"{header}\n\n{guidance}"
                        memory_context = _wrap_memory_guidance(guidance)
                except Exception as exc:
                    logger.warning(f"provide_memory exception for ALFWorld task={task_idx}: {exc}")
                    memory_context = ""
                    retrieval_scores = []
                memory_after = _model_usage_snapshot(model_wrapper)
                memory_retrieval_usage = _usage_delta(memory_after, memory_before)

            eval_result = adapter.run_one_episode(
                task_idx=task_idx,
                memory_context=memory_context,
                player_usage_totals=player_usage_totals,
                stage="sequential",
            )
            eval_result = _finalize_episode_result(eval_result)
            eval_result["dataset"] = args["dataset"]
            source_records.append(eval_result)

            key = f"{eval_result['task_idx']}:{eval_result['variation_idx']}"
            baseline_task_acc = (
                eval_result["final_score"]
                if args["memory_setting"] == "no_memory"
                else baseline_map.get(key)
            )

            retrieved_memory_texts = [
                (item.content if isinstance(item.content, str) else json.dumps(item.content, ensure_ascii=False))
                for item in memory_items
            ]
            retrieved_memory_types = [
                (
                    item.type.value
                    if hasattr(item, "type") and hasattr(item.type, "value")
                    else (str(item.type) if hasattr(item, "type") and item.type else args["memory_setting"])
                )
                for item in memory_items
            ]

            task_row: dict[str, Any] = {
                "cell_id": args["cell_id"],
                "dataset": args["dataset"],
                "task_idx": eval_result["task_idx"],
                "task_name": eval_result["task_name"],
                "variation_idx": eval_result["variation_idx"],
                "A": args["memory_model"],
                "B": args["player_model"],
                "retrieval_model": args["retrieval_model"],
                "embedding_model": args["retrieval_model"],
                "S": args["memory_setting"],
                "sequential_order": task_order,
                "retrieved_memory": retrieved_memory_texts,
                "retrieved_memory_types": retrieved_memory_types,
                "retrieval_scores": retrieval_scores,
                "memory_context": memory_context,
                "memory_retrieval_usage": memory_retrieval_usage,
                "task_acc": eval_result["final_score"],
                "baseline_task_acc": baseline_task_acc,
                "reward_trace": eval_result["reward_trace"],
                "score_trace": eval_result["score_trace"],
                "is_completed": eval_result["is_completed"],
                "trajectory_ref": eval_result.get("history_files", []),
                "trajectory": eval_result.get("history", {}),
                "llm_turns": eval_result["llm_turns"],
                "alfworld_job_dir": eval_result.get("alfworld_job_dir", ""),
                "alfworld_history_file": eval_result.get("alfworld_history_file", ""),
                "alfworld_difficulty": eval_result.get("alfworld_difficulty", ""),
                "error": eval_result.get("error", ""),
            }
            eval_records.append(task_row)

            if provider is not None:
                task_query = _build_task_query(eval_result)
                traj_data = _episode_result_to_trajectory_data(eval_result, task_query)
                source_item_label = f"alfworld_task_{task_idx}"
                try:
                    success, msg = provider.take_in_memory(traj_data)
                    event = {
                        "index": len(memory_state["memory_evolution"]) + 1,
                        "timestamp": datetime.now().isoformat(),
                        "framework": args["memory_setting"],
                        "source_item": source_item_label,
                        "take_in_success": success,
                        "take_in_message": msg,
                        "final_score": eval_result.get("final_score", 0.0),
                    }
                    if success and hasattr(provider, "_items") and getattr(provider, "_items"):
                        try:
                            ingested_content = str(getattr(provider._items[-1], "content", ""))
                            event["take_in_message_full"] = ingested_content
                            event["take_in_message_preview"] = ingested_content[:500]
                            event["take_in_message_length"] = len(ingested_content)
                        except Exception:
                            pass
                    memory_state["memory_evolution"].append(event)
                    memory_state["updated_at"] = datetime.now().isoformat()
                    if success:
                        logger.info(f"Memory ingested for sequential ALFWorld {source_item_label}: {msg}")
                    else:
                        logger.warning(f"Memory ingestion failed for sequential ALFWorld {source_item_label}: {msg}")
                except Exception as exc:
                    logger.warning(f"take_in_memory exception for sequential ALFWorld {source_item_label}: {exc}")
                    memory_state["memory_evolution"].append({
                        "index": len(memory_state["memory_evolution"]) + 1,
                        "timestamp": datetime.now().isoformat(),
                        "framework": args["memory_setting"],
                        "source_item": source_item_label,
                        "take_in_success": False,
                        "take_in_message": str(exc),
                    })
                snapshot = _collect_memory_pool_snapshot(provider)
                memory_state["memory_pool"] = snapshot
                memory_state["memory_pool_trace"].append({
                    "index": len(memory_state["memory_pool_trace"]) + 1,
                    "timestamp": datetime.now().isoformat(),
                    "source_item": source_item_label,
                    "memory_pool_size": len(snapshot),
                    "memory_pool": snapshot,
                })

            finished_units += 1
            _print_progress("sequential", finished_units, total_units, started_at)
    elif is_babyai_sequential:
        for task_order, src_item in enumerate(src_items):
            task_idx = int(src_item)
            selected = adapter.task_catalog[task_idx]
            task_label = str(selected.get("task_name", f"babyai_task_{task_idx}"))
            _print_task_start_progress(
                stage="sequential",
                task_name=task_label,
                done=finished_units,
                total=total_units,
                started_at=started_at,
            )

            retrieval_scores: list[float] = []
            memory_context = ""
            memory_items: list[MemoryItem] = []
            memory_retrieval_usage = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cache_tokens": 0,
                "cost_usd": 0.0,
                "api_call_count": 0,
                "real_input_tokens": 0,
                "real_output_tokens": 0,
            }

            if provider is not None and task_order > 0:
                ba_task_desc = _normalize_task_description(
                    selected.get("subgoals", []),
                    fallback=task_label,
                )
                query = (
                    f"Task: {task_label}\n"
                    f"Dataset: babyai\n"
                    f"Level: {selected.get('game_level', '')}\n"
                    f"Task description: {ba_task_desc}\n"
                )
                model_wrapper = provider.config.get("model") if hasattr(provider, "config") else None
                memory_before = _model_usage_snapshot(model_wrapper)
                try:
                    request = MemoryRequest(
                        query=query,
                        context="",
                        status=MemoryStatus.BEGIN,
                    )
                    response = _provide_memory_with_retry(
                        args,
                        provider,
                        request,
                        log_prefix=f"sequential_memory_babyai_{task_idx}",
                    )
                    guidance = _build_memory_guidance_from_response(response)
                    memory_items = response.memories if response and response.memories else []
                    retrieval_scores = _compute_retrieval_scores(
                        args,
                        memory_items,
                        query,
                        embedding_usage_totals,
                    )
                    if guidance:
                        header = framework_cfg.get("player_memory_header", "")
                        if header:
                            guidance = f"{header}\n\n{guidance}"
                        memory_context = _wrap_memory_guidance(guidance)
                except Exception as exc:
                    logger.warning(f"provide_memory exception for BabyAI task={task_idx}: {exc}")
                    memory_context = ""
                    retrieval_scores = []
                memory_after = _model_usage_snapshot(model_wrapper)
                memory_retrieval_usage = _usage_delta(memory_after, memory_before)

            eval_result = adapter.run_one_episode(
                task_idx=task_idx,
                memory_context=memory_context,
                player_usage_totals=player_usage_totals,
                stage="sequential",
            )
            eval_result = _finalize_episode_result(eval_result)
            eval_result["dataset"] = args["dataset"]
            source_records.append(eval_result)

            key = f"{eval_result['task_idx']}:{eval_result['variation_idx']}"
            baseline_task_acc = (
                eval_result["final_score"]
                if args["memory_setting"] == "no_memory"
                else baseline_map.get(key)
            )

            retrieved_memory_texts = [
                (item.content if isinstance(item.content, str) else json.dumps(item.content, ensure_ascii=False))
                for item in memory_items
            ]
            retrieved_memory_types = [
                (
                    item.type.value
                    if hasattr(item, "type") and hasattr(item.type, "value")
                    else (str(item.type) if hasattr(item, "type") and item.type else args["memory_setting"])
                )
                for item in memory_items
            ]

            task_row: dict[str, Any] = {
                "cell_id": args["cell_id"],
                "dataset": args["dataset"],
                "task_idx": eval_result["task_idx"],
                "task_name": eval_result["task_name"],
                "variation_idx": eval_result["variation_idx"],
                "A": args["memory_model"],
                "B": args["player_model"],
                "retrieval_model": args["retrieval_model"],
                "embedding_model": args["retrieval_model"],
                "S": args["memory_setting"],
                "sequential_order": task_order,
                "retrieved_memory": retrieved_memory_texts,
                "retrieved_memory_types": retrieved_memory_types,
                "retrieval_scores": retrieval_scores,
                "memory_context": memory_context,
                "memory_retrieval_usage": memory_retrieval_usage,
                "task_acc": eval_result["final_score"],
                "baseline_task_acc": baseline_task_acc,
                "reward_trace": eval_result["reward_trace"],
                "score_trace": eval_result["score_trace"],
                "is_completed": eval_result["is_completed"],
                "trajectory_ref": eval_result.get("history_files", []),
                "trajectory": eval_result.get("history", {}),
                "llm_turns": eval_result["llm_turns"],
                "babyai_job_dir": eval_result.get("babyai_job_dir", ""),
                "babyai_history_file": eval_result.get("babyai_history_file", ""),
                "babyai_level": eval_result.get("babyai_level", ""),
                "babyai_seed": eval_result.get("babyai_seed", ""),
                "babyai_difficulty": eval_result.get("babyai_difficulty", ""),
                "error": eval_result.get("error", ""),
            }
            eval_records.append(task_row)

            if provider is not None:
                task_query = _build_task_query(eval_result)
                traj_data = _episode_result_to_trajectory_data(eval_result, task_query)
                source_item_label = f"babyai_task_{task_idx}"
                try:
                    success, msg = provider.take_in_memory(traj_data)
                    event = {
                        "index": len(memory_state["memory_evolution"]) + 1,
                        "timestamp": datetime.now().isoformat(),
                        "framework": args["memory_setting"],
                        "source_item": source_item_label,
                        "take_in_success": success,
                        "take_in_message": msg,
                        "final_score": eval_result.get("final_score", 0.0),
                    }
                    if success and hasattr(provider, "_items") and getattr(provider, "_items"):
                        try:
                            ingested_content = str(getattr(provider._items[-1], "content", ""))
                            event["take_in_message_full"] = ingested_content
                            event["take_in_message_preview"] = ingested_content[:500]
                            event["take_in_message_length"] = len(ingested_content)
                        except Exception:
                            pass
                    memory_state["memory_evolution"].append(event)
                    memory_state["updated_at"] = datetime.now().isoformat()
                    if success:
                        logger.info(f"Memory ingested for sequential BabyAI {source_item_label}: {msg}")
                    else:
                        logger.warning(f"Memory ingestion failed for sequential BabyAI {source_item_label}: {msg}")
                except Exception as exc:
                    logger.warning(f"take_in_memory exception for sequential BabyAI {source_item_label}: {exc}")
                    memory_state["memory_evolution"].append({
                        "index": len(memory_state["memory_evolution"]) + 1,
                        "timestamp": datetime.now().isoformat(),
                        "framework": args["memory_setting"],
                        "source_item": source_item_label,
                        "take_in_success": False,
                        "take_in_message": str(exc),
                    })
                snapshot = _collect_memory_pool_snapshot(provider)
                memory_state["memory_pool"] = snapshot
                memory_state["memory_pool_trace"].append({
                    "index": len(memory_state["memory_pool_trace"]) + 1,
                    "timestamp": datetime.now().isoformat(),
                    "source_item": source_item_label,
                    "memory_pool_size": len(snapshot),
                    "memory_pool": snapshot,
                })

            finished_units += 1
            _print_progress("sequential", finished_units, total_units, started_at)
    elif is_harbor_sequential or is_webshop_sequential:
        for task_order, src_item in enumerate(src_items):
            _print_task_start_progress(
                stage="sequential",
                task_name=str(src_item),
                done=finished_units,
                total=total_units,
                started_at=started_at,
            )
            retrieval_scores: list[float] = []
            memory_context = ""
            memory_items: list[MemoryItem] = []
            memory_retrieval_usage = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cache_tokens": 0,
                "cost_usd": 0.0,
                "api_call_count": 0,
                "real_input_tokens": 0,
                "real_output_tokens": 0,
            }

            if provider is not None and task_order > 0:
                generic_task_desc = _normalize_task_description(
                    src_item,
                    fallback=f"{args['dataset']} task {src_item}",
                )
                query = (
                    f"Task: {src_item}\n"
                    f"Dataset: {args['dataset']}\n"
                    f"Task description: {generic_task_desc}\n"
                )
                model_wrapper = provider.config.get("model") if hasattr(provider, "config") else None
                memory_before = _model_usage_snapshot(model_wrapper)
                try:
                    request = MemoryRequest(
                        query=query,
                        context="",
                        status=MemoryStatus.BEGIN,
                    )
                    response = _provide_memory_with_retry(
                        args,
                        provider,
                        request,
                        log_prefix=f"sequential_memory_{src_item}",
                    )
                    guidance = _build_memory_guidance_from_response(response)
                    memory_items = response.memories if response and response.memories else []
                    if args["dataset"] in ("terminal_bench", "spider_dbt"):
                        retrieval_scores = []
                    else:
                        retrieval_scores = _compute_retrieval_scores(
                            args,
                            memory_items,
                            query,
                            embedding_usage_totals,
                        )
                    if guidance:
                        header = framework_cfg.get("player_memory_header", "")
                        if header:
                            guidance = f"{header}\n\n{guidance}"
                        memory_context = _wrap_memory_guidance(guidance)
                except Exception as exc:
                    logger.warning(f"provide_memory exception for {src_item}: {exc}")
                    memory_context = ""
                    retrieval_scores = []
                memory_after = _model_usage_snapshot(model_wrapper)
                memory_retrieval_usage = _usage_delta(memory_after, memory_before)

            if is_harbor_sequential:
                retry_attempt = 0
                max_retries = max(0, int(args.get("daytona_quota_max_retries", 20)))
                wait_seconds = max(1.0, float(args.get("daytona_quota_wait_seconds", 30.0)))
                while True:
                    eval_result = adapter.run_one_episode(
                        task_name=str(src_item),
                        memory_context=memory_context,
                        player_usage_totals=player_usage_totals,
                        stage="sequential",
                        output_root=output_root,
                    )
                    error_text = str(eval_result.get("error", "") or "")
                    is_daytona_quota_error = (
                        str(args.get("harbor_env", "")).strip().lower() == "daytona"
                        and ("Total disk limit exceeded" in error_text or "Failed to create sandbox" in error_text)
                    )
                    if not is_daytona_quota_error:
                        break
                    if retry_attempt >= max_retries:
                        logger.warning(
                            "Task %s still failed with Daytona quota error after %d retries; keep last result.",
                            src_item,
                            retry_attempt,
                        )
                        break
                    retry_attempt += 1
                    logger.warning(
                        "Task %s hit Daytona quota error; retry %d/%d after %.1fs wait.",
                        src_item,
                        retry_attempt,
                        max_retries,
                        wait_seconds,
                    )
                    time.sleep(wait_seconds)
            else:
                eval_result = adapter.run_one_episode(
                    task_name=str(src_item),
                    memory_context=memory_context,
                    player_usage_totals=player_usage_totals,
                    stage="sequential",
                    output_root=output_root,
                )
            eval_result = _finalize_episode_result(eval_result)
            eval_result["dataset"] = args["dataset"]
            source_records.append(eval_result)

            key = f"{eval_result['task_idx']}:{eval_result['variation_idx']}"
            baseline_task_acc = (
                eval_result["final_score"]
                if args["memory_setting"] == "no_memory"
                else baseline_map.get(key)
            )

            retrieved_memory_texts = [
                (item.content if isinstance(item.content, str) else json.dumps(item.content, ensure_ascii=False))
                for item in memory_items
            ]
            retrieved_memory_types = [
                (
                    item.type.value
                    if hasattr(item, "type") and hasattr(item.type, "value")
                    else (str(item.type) if hasattr(item, "type") and item.type else args["memory_setting"])
                )
                for item in memory_items
            ]

            task_row: dict[str, Any] = {
                "cell_id": args["cell_id"],
                "dataset": args["dataset"],
                "task_idx": eval_result["task_idx"],
                "task_name": eval_result["task_name"],
                "variation_idx": eval_result["variation_idx"],
                "A": args["memory_model"],
                "B": args["player_model"],
                "retrieval_model": args["retrieval_model"],
                "embedding_model": args["retrieval_model"],
                "S": args["memory_setting"],
                "sequential_order": task_order,
                "retrieved_memory": retrieved_memory_texts,
                "retrieved_memory_types": retrieved_memory_types,
                "retrieval_scores": retrieval_scores,
                "memory_context": memory_context,
                "memory_retrieval_usage": memory_retrieval_usage,
                "task_acc": eval_result["final_score"],
                "baseline_task_acc": baseline_task_acc,
                "reward_trace": eval_result["reward_trace"],
                "score_trace": eval_result["score_trace"],
                "is_completed": eval_result["is_completed"],
                "trajectory_ref": eval_result.get("history_files", []),
                "trajectory": eval_result.get("history", {}),
                "llm_turns": eval_result["llm_turns"],
                "harbor_job_dir": eval_result.get("harbor_job_dir", ""),
                "harbor_trial_name": eval_result.get("harbor_trial_name", ""),
                "webshop_job_dir": eval_result.get("webshop_job_dir", ""),
                "webshop_history_file": eval_result.get("webshop_history_file", ""),
                "webshop_task_id": eval_result.get("webshop_task_id", ""),
                "webshop_difficulty": eval_result.get("webshop_difficulty", ""),
                "error": eval_result.get("error", ""),
            }
            eval_records.append(task_row)

            if provider is not None:
                task_query = _build_task_query(eval_result)
                traj_data = _episode_result_to_trajectory_data(eval_result, task_query)
                try:
                    success, msg = provider.take_in_memory(traj_data)
                    event = {
                        "index": len(memory_state["memory_evolution"]) + 1,
                        "timestamp": datetime.now().isoformat(),
                        "framework": args["memory_setting"],
                        "source_item": src_item,
                        "take_in_success": success,
                        "take_in_message": msg,
                        "final_score": eval_result.get("final_score", 0.0),
                    }
                    if success and hasattr(provider, "_items") and getattr(provider, "_items"):
                        try:
                            ingested_content = str(getattr(provider._items[-1], "content", ""))
                            event["take_in_message_full"] = ingested_content
                            event["take_in_message_preview"] = ingested_content[:500]
                            event["take_in_message_length"] = len(ingested_content)
                        except Exception:
                            pass
                    memory_state["memory_evolution"].append(event)
                    memory_state["updated_at"] = datetime.now().isoformat()
                    if success:
                        logger.info(f"Memory ingested for sequential task {src_item}: {msg}")
                    else:
                        logger.warning(f"Memory ingestion failed for sequential task {src_item}: {msg}")
                except Exception as exc:
                    logger.warning(f"take_in_memory exception for sequential task {src_item}: {exc}")
                    memory_state["memory_evolution"].append({
                        "index": len(memory_state["memory_evolution"]) + 1,
                        "timestamp": datetime.now().isoformat(),
                        "framework": args["memory_setting"],
                        "source_item": src_item,
                        "take_in_success": False,
                        "take_in_message": str(exc),
                    })
                snapshot = _collect_memory_pool_snapshot(provider)
                memory_state["memory_pool"] = snapshot
                memory_state["memory_pool_trace"].append({
                    "index": len(memory_state["memory_pool_trace"]) + 1,
                    "timestamp": datetime.now().isoformat(),
                    "source_item": src_item,
                    "memory_pool_size": len(snapshot),
                    "memory_pool": snapshot,
                })

            finished_units += 1
            _print_progress("sequential", finished_units, total_units, started_at)
    else:
        # ========== FORMATION STAGE ==========
        run_formation_stage = args["memory_setting"] != "no_memory" or is_aime
        if run_formation_stage:
            for src_item in src_items:
                if is_harbor:
                    _print_task_start_progress(
                        stage="formation",
                        task_name=str(src_item),
                        done=finished_units,
                        total=total_units,
                        started_at=started_at,
                    )
                if is_scienceworld:
                    source_result = adapter.run_one_episode(
                        variation_idx=src_item,
                        memory_context="",
                        player_usage_totals=player_usage_totals,
                        stage="formation",
                    )
                elif is_aime:
                    source_result = adapter.run_one_episode(
                        task_name=str(src_item),
                        memory_context="",
                        player_usage_totals=player_usage_totals,
                        stage="formation",
                        output_root=output_root,
                    )
                else:
                    source_result = adapter.run_one_episode(
                        task_name=src_item,
                        memory_context="",
                        player_usage_totals=player_usage_totals,
                        stage="formation",
                        output_root=output_root,
                    )
                source_result = _finalize_episode_result(source_result)
                source_result["dataset"] = args["dataset"]
                source_records.append(source_result)

                # Feed trajectory to EvolveLab provider
                if provider is not None:
                    task_query = _build_task_query(source_result)
                    traj_data = _episode_result_to_trajectory_data(source_result, task_query)
                    try:
                        success, msg = provider.take_in_memory(traj_data)
                        event = {
                            "index": len(memory_state["memory_evolution"]) + 1,
                            "timestamp": datetime.now().isoformat(),
                            "framework": args["memory_setting"],
                            "source_item": src_item,
                            "take_in_success": success,
                            "take_in_message": msg,
                            "final_score": source_result.get("final_score", 0.0),
                        }
                        if success and hasattr(provider, "_items") and getattr(provider, "_items"):
                            try:
                                ingested_content = str(getattr(provider._items[-1], "content", ""))
                                event["take_in_message_full"] = ingested_content
                                event["take_in_message_preview"] = ingested_content[:500]
                                event["take_in_message_length"] = len(ingested_content)
                            except Exception:
                                pass
                        memory_state["memory_evolution"].append(event)
                        memory_state["updated_at"] = datetime.now().isoformat()
                        if success:
                            logger.info(f"Memory ingested for source {src_item}: {msg}")
                        else:
                            logger.warning(f"Memory ingestion failed for source {src_item}: {msg}")
                    except Exception as exc:
                        logger.warning(f"take_in_memory exception for {src_item}: {exc}")
                        memory_state["memory_evolution"].append({
                            "index": len(memory_state["memory_evolution"]) + 1,
                            "timestamp": datetime.now().isoformat(),
                            "framework": args["memory_setting"],
                            "source_item": src_item,
                            "take_in_success": False,
                            "take_in_message": str(exc),
                        })
                    snapshot = _collect_memory_pool_snapshot(provider)
                    memory_state["memory_pool"] = snapshot
                    memory_state["memory_pool_trace"].append({
                        "index": len(memory_state["memory_pool_trace"]) + 1,
                        "timestamp": datetime.now().isoformat(),
                        "source_item": src_item,
                        "memory_pool_size": len(snapshot),
                        "memory_pool": snapshot,
                    })
                finished_units += 1
                _print_progress("formation", finished_units, total_units, started_at)
        else:
            # no_memory: still run source tasks for baseline recording if needed
            pass

        # ========== EVALUATION STAGE ==========
        for eval_item in eval_items:
            if is_harbor:
                _print_task_start_progress(
                    stage="evaluation",
                    task_name=str(eval_item),
                    done=finished_units,
                    total=total_units,
                    started_at=started_at,
                )
            retrieval_scores: list[float] = []
            memory_context = ""
            memory_items: list[MemoryItem] = []

            if provider is not None:
                # Build query for this eval task
                if is_scienceworld:
                    sw_task_desc = _normalize_task_description(
                        adapter.env.get_task_description(),
                        fallback=f"{adapter.task_name} variation {eval_item}",
                    )
                    query = (
                        f"Task: {adapter.task_name}\n"
                        f"Variation: {eval_item}\n"
                        f"Task description: {sw_task_desc}\n"
                    )
                else:
                    eval_task_desc = _normalize_task_description(
                        eval_item,
                        fallback=f"{args['dataset']} task {eval_item}",
                    )
                    query = (
                        f"Task: {eval_item}\n"
                        f"Dataset: {args['dataset']}\n"
                        f"Task description: {eval_task_desc}\n"
                    )

                try:
                    request = MemoryRequest(
                        query=query,
                        context="",
                        status=MemoryStatus.BEGIN,
                    )
                    response = _provide_memory_with_retry(
                        args,
                        provider,
                        request,
                        log_prefix=f"evaluation_memory_{eval_item}",
                    )
                    memory_context = _build_memory_guidance_from_response(response)
                    memory_items = response.memories if response and response.memories else []
                    if args["dataset"] in ("terminal_bench", "spider_dbt"):
                        retrieval_scores = []
                    else:
                        # Compute retrieval scores using text-embedding-large API (wrapper layer)
                        retrieval_scores = _compute_retrieval_scores(
                            args,
                            memory_items,
                            query,
                            embedding_usage_totals,
                        )
                except Exception as exc:
                    logger.warning(f"provide_memory exception for {eval_item}: {exc}")
                    memory_context = ""
                    retrieval_scores = []

            # Build system-level memory guidance (aligned with FlashOAgents formatting)
            if memory_context:
                header = framework_cfg.get("player_memory_header", "")
                if header:
                    memory_context = f"{header}\n\n{memory_context}"
                memory_context = _wrap_memory_guidance(memory_context)

            if is_scienceworld:
                eval_result = adapter.run_one_episode(
                    variation_idx=eval_item,
                    memory_context=memory_context,
                    player_usage_totals=player_usage_totals,
                    stage="evaluation",
                )
            else:
                eval_result = adapter.run_one_episode(
                    task_name=eval_item,
                    memory_context=memory_context,
                    player_usage_totals=player_usage_totals,
                    stage="evaluation",
                    output_root=output_root,
                )
            eval_result = _finalize_episode_result(eval_result)

            key = f"{eval_result['task_idx']}:{eval_result['variation_idx']}"
            baseline_task_acc = (
                eval_result["final_score"]
                if args["memory_setting"] == "no_memory"
                else baseline_map.get(key)
            )

            # Build retrieved_memory text for output
            retrieved_memory_texts = [
                (item.content if isinstance(item.content, str) else json.dumps(item.content, ensure_ascii=False))
                for item in memory_items
            ]
            retrieved_memory_types = [
                (
                    item.type.value
                    if hasattr(item, "type") and hasattr(item.type, "value")
                    else (str(item.type) if hasattr(item, "type") and item.type else args["memory_setting"])
                )
                for item in memory_items
            ]

            task_row: dict[str, Any] = {
                "cell_id": args["cell_id"],
                "dataset": args["dataset"],
                "task_idx": eval_result["task_idx"],
                "task_name": eval_result["task_name"],
                "variation_idx": eval_result["variation_idx"],
                "A": args["memory_model"],
                "B": args["player_model"],
                "retrieval_model": args["retrieval_model"],
                "embedding_model": args["retrieval_model"],
                "S": args["memory_setting"],
                "retrieved_memory": retrieved_memory_texts,
                "retrieved_memory_types": retrieved_memory_types,
                "retrieval_scores": retrieval_scores,
                "task_acc": eval_result["final_score"],
                "baseline_task_acc": baseline_task_acc,
                "reward_trace": eval_result["reward_trace"],
                "score_trace": eval_result["score_trace"],
                "is_completed": eval_result["is_completed"],
                "trajectory_ref": eval_result.get("history_files", []),
                "trajectory": eval_result.get("history", {}),
                "llm_turns": eval_result["llm_turns"],
            }
            # Harbor-specific fields
            if is_harbor:
                task_row["harbor_job_dir"] = eval_result.get("harbor_job_dir", "")
                task_row["harbor_trial_name"] = eval_result.get("harbor_trial_name", "")
                task_row["error"] = eval_result.get("error", "")

            eval_records.append(task_row)
            finished_units += 1
            _print_progress("evaluation", finished_units, total_units, started_at)

    # ========== OUTPUT ==========
    memory_pool_snapshot = _collect_memory_pool_snapshot(provider)
    provider_diagnostics = _collect_provider_diagnostics(provider, memory_pool_snapshot)
    if provider_init_error:
        provider_diagnostics["provider_init_error"] = provider_init_error
        provider_diagnostics["provider_init_ok"] = False
    else:
        provider_diagnostics["provider_init_ok"] = True

    # Update memory_usage_totals from LiteLLMModelWrapper if provider was used
    if provider is not None:
        model_wrapper = provider.config.get("model")
        if isinstance(model_wrapper, LiteLLMModelWrapper):
            memory_usage_totals.prompt_tokens += model_wrapper._total_prompt_tokens
            memory_usage_totals.completion_tokens += model_wrapper._total_completion_tokens
            memory_usage_totals.cost_usd += model_wrapper._total_cost_usd
            memory_usage_totals.api_call_count += model_wrapper._api_call_count

    memory_state["memory_pool"] = memory_pool_snapshot
    memory_state["provider_diagnostics"] = provider_diagnostics
    memory_state["usage_totals"] = memory_usage_totals.to_payload()
    _safe_write_json(memory_state_path, memory_state, "memory_state")

    with source_level_path.open("w", encoding="utf-8") as wf:
        for row in source_records:
            wf.write(json.dumps(row, ensure_ascii=False) + "\n")

    with task_level_path.open("w", encoding="utf-8") as wf:
        for row in eval_records:
            wf.write(json.dumps(row, ensure_ascii=False) + "\n")

    avg_acc = 0.0
    if eval_records:
        avg_acc = sum(float(r["task_acc"]) for r in eval_records) / len(eval_records)
    run_duration_seconds = round(time.time() - run_started_at, 3)
    run_duration_hms = _format_duration(run_duration_seconds)

    player_payload = player_usage_totals.to_payload()
    memory_payload = memory_usage_totals.to_payload()
    embedding_payload = embedding_usage_totals.to_payload()

    live_ledger_enabled = bool(args.get("api_usage_live_ledger", False))
    for role, key_name, base_name, model_name, usage_payload in (
        ("player", "player_api_key", "player_api_base", args["player_model"], player_payload),
        ("memory", "memory_api_key", "memory_api_base", args["memory_model"], memory_payload),
        ("retrieval", "retrieval_api_key", "retrieval_api_base", args["retrieval_model"], embedding_payload),
    ):
        if live_ledger_enabled and role in {"player", "retrieval"}:
            continue
        api_key = str(args.get(key_name, "") or "")
        if not api_key:
            continue
        try:
            record_api_usage(
                api_key=api_key,
                model=model_name,
                usage=usage_payload,
                source=f"memory_bench_v5:{role}:{args.get('run_name', '')}",
                api_base=str(args.get(base_name, "") or ""),
            )
        except Exception as exc:
            logger.warning(
                f"record_api_usage failed role={role} run={args.get('run_name', '')}: {exc}"
            )

    # Unified J_src / J_eval for output
    if is_scienceworld and args.get("sequential_scienceworld_tasks", False):
        j_src = [f"{int(item['task_num'])}:{int(item['variation_idx'])}" for item in args.get("sw_src_tasks", [])]
        j_eval = []
    else:
        j_src = args.get("src_variations", args.get("src_tasks", []))
        j_eval = args.get("eval_variations", args.get("eval_tasks", []))

    summary_payload = {
        "schema_version": "ATIF-v1.6",
        "generated_at": datetime.now().isoformat(),
        "run_name": args["run_name"],
        "dataset": args["dataset"],
        "embedding_model": args["retrieval_model"],
        "cell_id": args["cell_id"],
        "task_idx": getattr(adapter, "task_idx", args.get("dataset")),
        "task_name": getattr(adapter, "task_name", args.get("dataset")),
        "memory_setting": args["memory_setting"],
        "run_duration_seconds": run_duration_seconds,
        "run_duration_hms": run_duration_hms,
        "J_src": j_src,
        "J_eval": j_eval,
        "history_src_path": str(source_level_path),
        "task_level_path": str(task_level_path),
        "task_result_count": len(eval_records),
        "memory_update_trace": memory_state["memory_evolution"],
        "memory_pool": memory_state["memory_pool"],
        "memory_pool_trace": memory_state["memory_pool_trace"],
        "provider_diagnostics": provider_diagnostics,
        "frozen_memory_state": memory_state["memory_pool"],
        "avg_acc": avg_acc,
        "token_usage": {
            "player": player_payload,
            "memory": memory_payload,
            "embedding": {
                **embedding_payload,
                "model": args["retrieval_model"],
            },
            "total_cost_usd": player_payload["cost_usd"] + memory_payload["cost_usd"],
            "total_api_call_count": player_payload["api_call_count"]
            + memory_payload["api_call_count"]
            + embedding_payload["api_call_count"],
            "total_real_input_tokens": player_payload["real_input_tokens"]
            + memory_payload["real_input_tokens"]
            + embedding_payload["real_input_tokens"],
            "total_real_output_tokens": player_payload["real_output_tokens"]
            + memory_payload["real_output_tokens"]
            + embedding_payload["real_output_tokens"],
        },
    }

    trajectory_rows = eval_records if eval_records else source_records
    trajectory_fallback_rows = [
        {
            "task_idx": row.get("task_idx"),
            "variation_idx": row.get("variation_idx", 0),
            "task_name": row.get("task_name", ""),
            "task_acc": row.get("task_acc", row.get("final_score", 0.0)),
            "is_completed": row.get("is_completed", False),
            "error": row.get("error", ""),
            "warning": "row downgraded due to disk/quota pressure",
        }
        for row in trajectory_rows
    ]
    aggregate_written = _safe_write_jsonl(
        aggregate_path,
        trajectory_rows,
        "aggregate",
        fallback_rows=trajectory_fallback_rows,
    )
    _safe_write_json(summary_path, summary_payload, "summary")

    state_level_payload = {
        "cell_id": args["cell_id"],
        "dataset": args["dataset"],
        "A": args["memory_model"],
        "B": args["player_model"],
        "retrieval_model": args["retrieval_model"],
        "embedding_model": args["retrieval_model"],
        "S": args["memory_setting"],
        "run_duration_seconds": run_duration_seconds,
        "run_duration_hms": run_duration_hms,
        "J_src": j_src,
        "J_eval": j_eval,
        "history_src": str(source_level_path),
        "memory_update_trace": memory_state["memory_evolution"],
        "memory_pool": memory_state["memory_pool"],
        "memory_pool_trace": memory_state["memory_pool_trace"],
        "provider_diagnostics": provider_diagnostics,
        "frozen_memory_state": memory_state["memory_pool"],
        "avg_acc": avg_acc,
        "token_usage": {
            "player": player_payload,
            "memory": memory_payload,
            "embedding": {
                **embedding_payload,
                "model": args["retrieval_model"],
            },
        },
        "task_result_ids": [
            f"{row['task_idx']}:{row['variation_idx']}" for row in eval_records
        ],
        "task_level_path": str(task_level_path),
        "aggregate_path": str(aggregate_path),
        "summary_path": str(summary_path),
    }
    state_level_payload["aggregate_written"] = aggregate_written
    _safe_write_json(
        state_level_path,
        state_level_payload,
        "state_level",
    )

    print(f"State-level output: {state_level_path}", flush=True)
    print(f"Task-level output: {task_level_path}", flush=True)
    print(f"Aggregate output: {aggregate_path}", flush=True)
    print(f"Summary output: {summary_path}", flush=True)


def _validate_args(args: dict[str, Any]) -> None:
    if args["memory_setting"] not in FRAMEWORK_REGISTRY:
        raise ValueError(f"Unsupported memory_setting: {args['memory_setting']}")
    if not args["player_api_base"]:
        raise ValueError("Missing player_api_base.")
    if not args["player_api_key"]:
        raise ValueError("Missing player_api_key.")
    if not args["player_model"]:
        raise ValueError("Missing player_model.")
    if not args["memory_api_base"]:
        raise ValueError("Missing memory_api_base.")
    if not args["memory_api_key"]:
        raise ValueError("Missing memory_api_key.")
    if not args["memory_model"]:
        raise ValueError("Missing memory_model.")
    if not args["retrieval_api_base"]:
        raise ValueError("Missing retrieval_api_base.")
    if not args["retrieval_api_key"]:
        raise ValueError("Missing retrieval_api_key.")
    if not args["retrieval_model"]:
        raise ValueError("Missing retrieval_model.")

    if args.get("pointwise_build_data", False):
        if args["dataset"] not in ("aime2025", "scienceworld", "terminal_bench", "spider_dbt", "alfworld", "babyai", "webshop"):
            raise ValueError("point-wise build mode requires --dataset aime2025|scienceworld|terminal_bench|spider_dbt|alfworld|babyai|webshop")
        # Determine whether any selected framework actually needs a frozen evolvelab pool
        _pw_settings = set(args.get("batch_memory_settings", []) or [])
        _needs_frozen_pool = any(
            s not in ("no_memory", "skillrl") for s in _pw_settings
        ) if _pw_settings else True  # conservative: require if batch is empty / "all"
        if _needs_frozen_pool:
            if not args.get("use_frozen_memory_pool", False):
                raise ValueError("point-wise build mode requires --use-frozen-memory-pool")
            frozen_root = args.get("frozen_memory_storage_root")
            if not frozen_root:
                raise ValueError("point-wise build mode requires --frozen-memory-storage-root")
            if not Path(frozen_root).expanduser().exists():
                raise ValueError(f"Frozen memory storage root does not exist: {frozen_root}")

        for name in args.get("exclude_memory_settings", []):
            if name not in FRAMEWORK_REGISTRY:
                raise ValueError(f"Unknown memory setting in --exclude-memory-settings: {name}")
        for name in args.get("batch_memory_settings", []):
            if name == "all":
                continue
            if name not in FRAMEWORK_REGISTRY:
                raise ValueError(f"Unknown memory setting in --batch-memory-settings: {name}")

    if int(args.get("max_step_idx", 100) or 0) <= 0:
        raise ValueError("--max-step-idx must be a positive integer.")

    dataset = args["dataset"]
    if dataset == "scienceworld":
        if args.get("pointwise_build_data", False):
            if len(args.get("sw_pointwise_items", [])) < 1:
                raise ValueError("point-wise build mode for scienceworld requires sampled items (sw_pointwise_items).")
        elif args.get("sequential_scienceworld_tasks", False):
            if len(args.get("sw_src_tasks", [])) < 1:
                raise ValueError("--sequential-scienceworld-tasks requires --sw-src-task-nums with at least 1 item.")
        else:
            if len(args.get("src_variations", [])) < 1:
                raise ValueError("src_variations must have at least 1 item for scienceworld.")
            if len(args.get("eval_variations", [])) < 1:
                raise ValueError("eval_variations must have at least 1 item for scienceworld.")
            overlap = set(args["src_variations"]) & set(args["eval_variations"])
            if overlap:
                raise ValueError(f"src/eval variations overlap: {sorted(overlap)}")
    elif dataset in ("terminal_bench", "spider_dbt"):
        harbor_env = str(args.get("harbor_env", "")).strip().lower()
        if harbor_env == "daytona":
            has_daytona_auth = bool(
                os.environ.get("DAYTONA_API_KEY")
                or os.environ.get("DAYTONA_JWT_TOKEN")
                or os.environ.get("DAYTONA_API_TOKEN")
            )
            if not has_daytona_auth:
                raise ValueError(
                    "harbor_env=daytona requires DAYTONA_API_KEY or DAYTONA_JWT_TOKEN (or DAYTONA_API_TOKEN). "
                    "Otherwise use --harbor-env docker."
                )
        if args.get("pointwise_build_data", False):
            if len(args.get("src_tasks", [])) < 1:
                raise ValueError("point-wise build mode for harbor datasets requires --src-tasks with at least 1 task.")
            return
        if args.get("sequential_harbor_tasks", False):
            if len(args.get("src_tasks", [])) < 1:
                raise ValueError("--sequential-harbor-tasks requires --src-tasks with at least 1 task.")
        else:
            if args["memory_setting"] != "no_memory":
                if len(args.get("src_tasks", [])) < 1:
                    raise ValueError("src_tasks must have at least 1 item for harbor datasets.")
            if len(args.get("eval_tasks", [])) < 1:
                raise ValueError("eval_tasks must have at least 1 item for harbor datasets.")
    elif dataset == "aime2025":
        if len(args.get("src_tasks", [])) < 1:
            raise ValueError("src_tasks must have at least 1 item for aime2025.")
    elif dataset == "alfworld":
        if args.get("pointwise_build_data", False):
            if len(args.get("aw_pointwise_items", [])) < 1:
                raise ValueError("point-wise build mode for alfworld requires sampled items (aw_pointwise_items).")
            if not Path(str(args.get("alfworld_base_config", ""))).expanduser().exists():
                raise ValueError(f"ALFWorld base config not found: {args.get('alfworld_base_config')}")
            if not Path(str(args.get("alfworld_label_path", ""))).expanduser().exists():
                raise ValueError(f"ALFWorld label file not found: {args.get('alfworld_label_path')}")
            return
        if not bool(args.get("sequential_alfworld_tasks", False)):
            raise ValueError("alfworld currently supports sequential mode only. Please set --sequential-alfworld-tasks.")
        if len(args.get("aw_src_tasks", [])) < 1:
            raise ValueError("--sequential-alfworld-tasks requires --aw-src-task-ids with at least 1 task index.")
        if not Path(str(args.get("alfworld_base_config", ""))).expanduser().exists():
            raise ValueError(f"ALFWorld base config not found: {args.get('alfworld_base_config')}")
        if not Path(str(args.get("alfworld_label_path", ""))).expanduser().exists():
            raise ValueError(f"ALFWorld label file not found: {args.get('alfworld_label_path')}")
    elif dataset == "babyai":
        if args.get("pointwise_build_data", False):
            if len(args.get("babyai_level_ids", [])) < 1:
                raise ValueError("point-wise build mode for babyai requires sampled level ids.")
            if not Path(str(args.get("babyai_label_path", ""))).expanduser().exists():
                raise ValueError(f"BabyAI label file not found: {args.get('babyai_label_path')}")
            return
        if not bool(args.get("sequential_babyai_tasks", False)):
            raise ValueError("babyai currently supports sequential mode only. Please set --sequential-babyai-tasks.")
        if len(args.get("babyai_level_ids", [])) < 1:
            raise ValueError("--sequential-babyai-tasks requires --babyai-level-ids with at least 1 level index.")
        if not Path(str(args.get("babyai_label_path", ""))).expanduser().exists():
            raise ValueError(f"BabyAI label file not found: {args.get('babyai_label_path')}")
    elif dataset == "webshop":
        if args.get("pointwise_build_data", False):
            if len(args.get("webshop_task_ids", [])) < 1:
                raise ValueError("point-wise build mode for webshop requires sampled task ids.")
            if not Path(str(args.get("webshop_label_path", ""))).expanduser().exists():
                raise ValueError(f"WebShop label file not found: {args.get('webshop_label_path')}")
            return
        if not bool(args.get("sequential_webshop_tasks", False)):
            raise ValueError("webshop currently supports sequential mode only. Please set --sequential-webshop-tasks.")
        if len(args.get("webshop_task_ids", [])) < 1:
            raise ValueError("--sequential-webshop-tasks requires --webshop-src-task-ids with at least 1 task index.")
        if not Path(str(args.get("webshop_label_path", ""))).expanduser().exists():
            raise ValueError(f"WebShop label file not found: {args.get('webshop_label_path')}")
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")


def parse_args() -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Dataset-agnostic memory benchmark runner."
    )
    parser.add_argument(
        "--dataset", type=str, default="scienceworld",
        choices=["scienceworld", "terminal_bench", "spider_dbt", "aime2025", "alfworld", "babyai", "webshop"],
    )
    parser.add_argument(
        "--memory_setting",
        type=str,
        default="no_memory",
        help=(
            "Memory setting to run. Supports single value (e.g. no_memory), "
            "comma-separated values (e.g. no_memory,agent_kb,expel), or 'all'."
        ),
    )
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--outputs-dir", type=str, default="outputs_memory_v2")
    parser.add_argument("--cell-id", type=str, default=None)

    # ScienceWorld-specific
    sw_group = parser.add_argument_group("ScienceWorld options")
    sw_group.add_argument("--task-num", type=int, default=13)
    sw_group.add_argument("--src-variations", type=str, default=None)
    sw_group.add_argument("--eval-variations", type=str, default=None)
    sw_group.add_argument("--sequential-scienceworld-tasks", action="store_true",
                          help="Run ScienceWorld source tasks sequentially across multiple core tasks (source-only memory build).")
    sw_group.add_argument("--sw-src-task-nums", type=str, default=None,
                          help="Comma-separated ScienceWorld core task indices for sequential source-only runs.")
    sw_group.add_argument("--sw-src-variation-idxs", type=str, default=None,
                          help="Comma-separated variation indices aligned with --sw-src-task-nums. If omitted, use --sw-default-variation-idx.")
    sw_group.add_argument("--sw-default-variation-idx", type=int, default=0,
                          help="Default variation index used for each task in sequential ScienceWorld mode.")
    sw_group.add_argument("--jar_path", type=str, default=None)
    sw_group.add_argument("--env-step-limit", type=int, default=50)
    sw_group.add_argument("--output-path-prefix", type=str, default="save-histories")
    sw_group.add_argument("--max-episode-per-file", type=int, default=1000)
    sw_group.add_argument(
        "--scienceworld-jobs-dir",
        type=str,
        default=None,
        help="Directory for per-task ScienceWorld run folders and save_histories.json artifacts.",
    )
    sw_group.add_argument("--sw-pointwise-sample-size", type=int, default=15,
                          help="ScienceWorld point-wise sample size across all core-task variations.")
    sw_group.add_argument("--sw-pointwise-core-task-count", type=int, default=30,
                          help="How many ScienceWorld core tasks are considered for point-wise sampling.")
    sw_group.add_argument("--sw-pointwise-random-seed", type=int, default=None,
                          help="Random seed for ScienceWorld point-wise sampling. If omitted, uses --seed.")

    # Harbor-specific (terminal_bench / spider_dbt)
    harbor_group = parser.add_argument_group("Harbor options")
    harbor_group.add_argument("--src-tasks", type=str, default=None,
                              help="Comma-separated source task names for harbor datasets")
    harbor_group.add_argument("--eval-tasks", type=str, default=None,
                              help="Comma-separated eval task names for harbor datasets")
    harbor_group.add_argument("--harbor-agent", type=str, default="terminus-2")
    harbor_group.add_argument("--harbor-env", type=str, default="daytona")
    harbor_group.add_argument("--harbor-jobs-dir", type=str, default=None)
    harbor_group.add_argument("--harbor-bin", type=str, default=None,
                              help="Optional path or executable name for harbor CLI")
    harbor_group.add_argument("--harbor-dataset-path", type=str, default=None,
                              help="Path for spider_dbt dataset")
    harbor_group.add_argument("--harbor-dataset-version", type=str, default="terminal-bench@2.0",
                              help="Dataset spec for terminal_bench")
    harbor_group.add_argument("--harbor-timeout", type=int, default=3600,
                              help="Timeout in seconds for each harbor run")
    harbor_group.add_argument("--harbor-timeout-multiplier", type=float, default=None,
                              help="Pass through to harbor --timeout-multiplier")
    harbor_group.add_argument("--harbor-agent-timeout-multiplier", type=float, default=None,
                              help="Pass through to harbor --agent-timeout-multiplier")
    harbor_group.add_argument("--harbor-verifier-timeout-multiplier", type=float, default=None,
                              help="Pass through to harbor --verifier-timeout-multiplier")
    harbor_group.add_argument("--harbor-agent-setup-timeout-multiplier", type=float, default=None,
                              help="Pass through to harbor --agent-setup-timeout-multiplier")
    harbor_group.add_argument("--harbor-environment-build-timeout-multiplier", type=float, default=None,
                              help="Pass through to harbor --environment-build-timeout-multiplier")
    harbor_group.add_argument("--sequential-harbor-tasks", action="store_true",
                              help="Run harbor src_tasks sequentially with memory updates; first task runs without retrieved memory.")
    harbor_group.add_argument("--daytona-quota-max-retries", type=int, default=20,
                              help="When harbor_env=daytona and sandbox disk quota is exceeded, retry each task this many times.")
    harbor_group.add_argument("--daytona-quota-wait-seconds", type=float, default=30.0,
                              help="Sleep seconds between retries after daytona quota errors.")

    # ALFWorld-specific
    aw_group = parser.add_argument_group("ALFWorld options")
    aw_group.add_argument("--sequential-alfworld-tasks", action="store_true",
                          help="Run ALFWorld source tasks sequentially across selected task indices (source-only memory build).")
    aw_group.add_argument("--aw-src-task-ids", type=str, default=None,
                          help="Comma-separated ALFWorld task indices for sequential source-only runs.")
    aw_group.add_argument("--alfworld-base-config", type=str,
                          default="/data3/caiyishuo/gxy/code/AgentBoard-main/agentboard/environment/alfworld/base_config.yaml",
                          help="Path to ALFWorld base_config.yaml")
    aw_group.add_argument("--alfworld-label-path", type=str,
                          default="/data3/caiyishuo/gxy/code/AgentBoard-main/data/alfworld/test.jsonl",
                          help="Path to ALFWorld label jsonl (AgentBoard format).")
    aw_group.add_argument("--alfworld-split", type=str, default="eval_out_of_distribution",
                          help="ALFWorld split passed to alfworld env (e.g. eval_out_of_distribution).")
    aw_group.add_argument("--alfworld-jobs-dir", type=str, default=None,
                          help="Directory for per-task ALFWorld run folders and save_histories.json artifacts.")
    aw_group.add_argument("--aw-pointwise-sample-size", type=int, default=15,
                          help="How many ALFWorld tasks to sample for point-wise runs.")
    aw_group.add_argument("--aw-pointwise-random-seed", type=int, default=None,
                          help="Random seed for ALFWorld point-wise sampling. If omitted, uses --seed.")
    aw_group.add_argument("--aw-pointwise-exclude-task-ids", type=str, default=None,
                          help="Comma-separated ALFWorld task ids to exclude from point-wise sampling.")
    aw_group.add_argument("--aw-pointwise-task-ids", type=str, default=None,
                          help="Comma-separated ALFWorld task ids to use directly (skips random sampling).")

    # BabyAI-specific
    ba_group = parser.add_argument_group("BabyAI options")
    ba_group.add_argument("--sequential-babyai-tasks", action="store_true",
                          help="Run BabyAI source tasks sequentially across selected level ids (source-only memory build).")
    ba_group.add_argument("--babyai-level-ids", type=str, default=None,
                          help="Comma-separated BabyAI level ids (e.g., 1,2,3).")
    ba_group.add_argument("--babyai-env-num-per-task", type=int, default=1,
                          help="How many seeds to run per BabyAI level.")
    ba_group.add_argument("--babyai-label-path", type=str,
                          default="/data3/caiyishuo/gxy/code/AgentBoard-main/data/babyai/test.jsonl",
                          help="Path to BabyAI label jsonl (AgentBoard format).")
    ba_group.add_argument("--babyai-jobs-dir", type=str, default=None,
                          help="Directory for per-task BabyAI run folders and save_histories.json artifacts.")
    ba_group.add_argument("--babyai-pointwise-sample-size", type=int, default=15,
                          help="How many BabyAI levels to sample for point-wise runs.")
    ba_group.add_argument("--babyai-pointwise-random-seed", type=int, default=None,
                          help="Random seed for BabyAI point-wise sampling. If omitted, uses --seed.")
    ba_group.add_argument("--babyai-pointwise-candidate-level-ids", type=str, default=None,
                          help="Comma-separated BabyAI level ids used as point-wise sampling candidates. Defaults to 1..40.")
    ba_group.add_argument("--babyai-pointwise-exclude-level-ids", type=str, default=None,
                          help="Comma-separated BabyAI level ids to exclude from point-wise sampling.")

    # WebShop-specific
    ws_group = parser.add_argument_group("WebShop options")
    ws_group.add_argument("--sequential-webshop-tasks", action="store_true",
                          help="Run WebShop source tasks sequentially across selected task ids (source-only memory build).")
    ws_group.add_argument("--webshop-src-task-ids", type=str, default=None,
                          help="Comma-separated WebShop task ids (e.g., 0,1,2).")
    ws_group.add_argument("--webshop-label-path", type=str,
                          default="/data3/caiyishuo/gxy/code/AgentBoard-main/data/webshop/test.jsonl",
                          help="Path to WebShop label jsonl (AgentBoard format).")
    ws_group.add_argument("--webshop-web-url", type=str, default="http://127.0.0.1:3000",
                          help="WebShop backend URL used by AgentBoard webshop environment.")
    ws_group.add_argument("--webshop-jobs-dir", type=str, default=None,
                          help="Directory for per-task WebShop run folders and save_histories.json artifacts.")
    ws_group.add_argument("--webshop-pointwise-sample-size", type=int, default=15,
                          help="How many WebShop tasks to sample for point-wise runs.")
    ws_group.add_argument("--webshop-pointwise-random-seed", type=int, default=None,
                          help="Random seed for WebShop point-wise sampling. If omitted, uses --seed.")
    ws_group.add_argument("--webshop-pointwise-candidate-task-ids", type=str, default=None,
                          help="Comma-separated WebShop task ids used as point-wise sampling candidates. Defaults to all ids in label file.")
    ws_group.add_argument("--webshop-pointwise-exclude-task-ids", type=str, default=None,
                          help="Comma-separated WebShop task ids to exclude from point-wise sampling.")
    ws_group.add_argument("--webshop-num-products", type=int, default=None,
                          help="Number of products to load (e.g., 1000 for fast startup). Default: use items_shuffle.json DEFAULT_FILE_PATH as-is.")
    ws_group.add_argument("--webshop-random-src-count", type=int, default=None,
                          help="Randomly select this many task ids as src tasks for sequential mode. "
                               "If set, --webshop-src-task-ids is not required.")

    # AIME2025-specific
    aime_group = parser.add_argument_group("AIME2025 options")
    aime_group.add_argument("--aime-config", type=str, default="AIME2025-I",
                            help="HuggingFace config name, e.g. AIME2025-I or AIME2025-II")
    aime_group.add_argument("--aime-split", type=str, default="test",
                            help="Dataset split for AIME2025")
    aime_group.add_argument("--aime-task-limit", type=int, default=None,
                            help="If set and --src-tasks is empty, auto-use indices 0..limit-1")

    parser.add_argument("--baseline-task-table", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory-setting", type=str, default="no_memory",
                        help="Memory framework to use (e.g., no_memory, agent_kb, expel, dynamic_cheatsheet, …). "
                             "Comma-separated list runs them sequentially.")

    parser.add_argument("--pointwise-build-data", action="store_true",
                        help="Build point-wise data by running all selected memory frameworks on supported datasets.")
    parser.add_argument("--batch-memory-settings", type=str, default="all",
                        help="Comma-separated memory settings to run in batch, or 'all'.")
    parser.add_argument("--exclude-memory-settings", type=str, default="",
                        help="Comma-separated memory settings to exclude in batch mode.")
    parser.add_argument("--pointwise-top-k", type=int, default=3,
                        help="Top-k retrieved memories per framework/task for point-wise runs.")
    parser.add_argument("--pointwise-output-file", type=str, default="point_wise.jsonl",
                        help="Output JSONL file name for point-wise records.")
    parser.add_argument("--use-frozen-memory-pool", action="store_true",
                        help="Load frozen memory storage for provider initialization.")
    parser.add_argument("--frozen-memory-storage-root", type=str,
                        default=DEFAULT_FROZEN_MEMORY_STORAGE_ROOT,
                        help="Root directory containing per-framework frozen storage folders.")

    # API / model settings
    parser.add_argument("--api-base", type=str, default=DEFAULT_OPENAI_API_BASE)
    parser.add_argument("--api-key", type=str, default=DEFAULT_OPENAI_API_KEY)
    parser.add_argument("--player-api-base", type=str, default=None)
    parser.add_argument("--player-api-key", type=str, default=None)
    parser.add_argument("--player-model", type=str, default=DEFAULT_PLAYER_MODEL)
    parser.add_argument("--memory-model", type=str, default=DEFAULT_PLAYER_MODEL)
    parser.add_argument("--memory-api-base", type=str, default=None)
    parser.add_argument("--memory-api-key", type=str, default=None)
    parser.add_argument("--retrieval-api-base", type=str, default=None)
    parser.add_argument("--retrieval-api-key", type=str, default=None)
    parser.add_argument("--retrieval-model", type=str, default=DEFAULT_RETRIEVAL_MODEL)
    parser.add_argument(
        "--disable-retrieval-embedding",
        action="store_true",
        help="Disable embedding API calls for retrieval score diagnostics; use provider score/token overlap instead.",
    )
    parser.add_argument(
        "--enable-retrieval-embedding",
        action="store_true",
        help="Force-enable retrieval embedding API calls (disabled by default).",
    )

    parser.add_argument(
        "--player-system-prompt",
        type=str,
        default="You are a careful ScienceWorld agent. Select exactly one valid action.",
    )
    parser.add_argument("--player-temperature", type=float, default=0.2)
    parser.add_argument("--player-max-tokens", type=int, default=512)
    parser.add_argument("--memory-temperature", type=float, default=0.2)
    parser.add_argument("--memory-max-tokens", type=int, default=1024)
    parser.add_argument("--memory-max-chars-from-trajectory", type=int, default=120000)
    parser.add_argument("--retrieve-top-k", type=int, default=3)
    parser.add_argument("--llm-timeout-seconds", type=float, default=120.0)
    parser.add_argument("--llm-max-retries", type=int, default=2)
    parser.add_argument("--llm-retry-backoff-seconds", type=float, default=2.0)
    parser.add_argument("--num-workers", type=int, default=1,
                        help="Parallel workers for multi-framework runs and point-wise build units.")
    parser.add_argument(
        "--max-step-idx",
        type=int,
        default=100,
        help=(
            "Global upper bound for multi-step interaction turns (step_idx). "
            "Used by ScienceWorld and passed to Harbor terminus-2 as max_turns."
        ),
    )
    parser_default_max_step_idx = parser.get_default("max_step_idx")
    parser.add_argument("--verbose-progress", action="store_true")
    parser.add_argument(
        "--verbose-episode-progress",
        action="store_true",
        help="Print per-episode step progress (global task/run progress is always printed).",
    )
    parser.add_argument("--progress-every-steps", type=int, default=5)
    parser.add_argument(
        "--agentboard-disable-parser",
        action="store_true",
        help=(
            "Disable AgentBoard VanillaAgent action parser. "
            "Default keeps parser enabled for stable action extraction."
        ),
    )
    parser.add_argument(
        "--api-usage-live-ledger",
        action="store_true",
        help="Incrementally append player/retrieval api usage to ledger during run.",
    )

    simplification_group = parser.add_argument_group("Game simplifications")
    simplification_group.add_argument("--simplifications-preset", choices=["easy"])
    simplification_group.add_argument("--teleport", action="store_true")
    simplification_group.add_argument("--self-watering-plants", action="store_true")
    simplification_group.add_argument("--open-containers", action="store_true")
    simplification_group.add_argument("--open-doors", action="store_true")
    simplification_group.add_argument("--no-electrical", action="store_true")

    args = vars(parser.parse_args())

    raw_batch_memory_settings = args.get("batch_memory_settings")
    args["batch_memory_settings"] = _parse_str_list(args.get("batch_memory_settings", "all"))
    if not args["batch_memory_settings"]:
        args["batch_memory_settings"] = ["all"]
    if (
        args.get("pointwise_build_data", False)
        and raw_batch_memory_settings in (None, "", "all")
        and str(args.get("memory_setting", "")).strip()
        and str(args.get("memory_setting", "")).strip() != "all"
    ):
        args["batch_memory_settings"] = _parse_str_list(str(args.get("memory_setting", "")).strip())
    args["exclude_memory_settings"] = _parse_str_list(args.get("exclude_memory_settings", ""))

    # Parse dataset-specific list arguments
    dataset = args["dataset"]
    if dataset == "scienceworld":
        if args.get("scienceworld_jobs_dir") is None:
            args["scienceworld_jobs_dir"] = str(Path(__file__).resolve().parent / "jobs_bench")
        if args.get("pointwise_build_data", False):
            args["src_variations"] = []
            args["eval_variations"] = []
            args["sw_src_tasks"] = []
            args["sw_pointwise_items"] = _sample_scienceworld_pointwise_items(args)
        elif args.get("sequential_scienceworld_tasks", False):
            if args.get("sw_src_task_nums") is None:
                parser.error("--sequential-scienceworld-tasks requires --sw-src-task-nums.")
            sw_task_nums = _parse_int_list(args["sw_src_task_nums"])
            if not sw_task_nums:
                parser.error("--sw-src-task-nums must have at least one task index.")

            if args.get("sw_src_variation_idxs") is not None:
                sw_variations = _parse_int_list(args["sw_src_variation_idxs"])
                if not sw_variations:
                    parser.error("--sw-src-variation-idxs is provided but empty.")
                if len(sw_variations) == 1 and len(sw_task_nums) > 1:
                    sw_variations = sw_variations * len(sw_task_nums)
                if len(sw_variations) != len(sw_task_nums):
                    parser.error("--sw-src-variation-idxs must match --sw-src-task-nums length (or provide a single value).")
            else:
                default_var = int(args.get("sw_default_variation_idx", 0))
                sw_variations = [default_var] * len(sw_task_nums)

            args["sw_src_tasks"] = [
                {"task_num": int(t), "variation_idx": int(v)}
                for t, v in zip(sw_task_nums, sw_variations)
            ]
            args["src_variations"] = []
            args["eval_variations"] = []
        else:
            if args["src_variations"] is None or args["eval_variations"] is None:
                parser.error("--src-variations and --eval-variations are required for scienceworld.")
            args["src_variations"] = _parse_int_list(args["src_variations"])
            args["eval_variations"] = _parse_int_list(args["eval_variations"])
            args["sw_src_tasks"] = []
        args["simplification_str"] = _build_simplification_str(args)
    elif dataset in ("terminal_bench", "spider_dbt"):
        if args["src_tasks"] is not None:
            args["src_tasks"] = _parse_str_list(args["src_tasks"])
        else:
            args["src_tasks"] = []
        if args.get("pointwise_build_data", False):
            if not args["src_tasks"]:
                parser.error("--pointwise-build-data for harbor datasets requires --src-tasks.")
            if args["eval_tasks"] is not None:
                args["eval_tasks"] = _parse_str_list(args["eval_tasks"])
            else:
                args["eval_tasks"] = []
        elif args.get("sequential_harbor_tasks", False):
            if not args["src_tasks"]:
                parser.error("--sequential-harbor-tasks requires --src-tasks.")
            if args["eval_tasks"] is not None:
                args["eval_tasks"] = _parse_str_list(args["eval_tasks"])
            else:
                args["eval_tasks"] = []
        else:
            if args["eval_tasks"] is None:
                parser.error("--eval-tasks is required for harbor datasets (unless --sequential-harbor-tasks).")
            args["eval_tasks"] = _parse_str_list(args["eval_tasks"])
        # Set defaults for harbor
        if args["harbor_jobs_dir"] is None:
            args["harbor_jobs_dir"] = str(HARBOR_PATH / "jobs_bench")
    elif dataset == "aime2025":
        if args["src_tasks"] is not None:
            args["src_tasks"] = _parse_str_list(args["src_tasks"])
        else:
            args["src_tasks"] = []
        if args.get("aime_task_limit") is not None:
            limit = int(args["aime_task_limit"])
            if limit <= 0:
                parser.error("--aime-task-limit must be > 0")
            if not args["src_tasks"]:
                args["src_tasks"] = [str(i) for i in range(limit)]
            else:
                args["src_tasks"] = args["src_tasks"][:limit]
        if not args["src_tasks"]:
            parser.error("--src-tasks is required for aime2025 (or set --aime-task-limit).")
        args["eval_tasks"] = []
    elif dataset == "alfworld":
        if args.get("alfworld_jobs_dir") is None:
            args["alfworld_jobs_dir"] = str(Path(__file__).resolve().parent / "jobs_bench_alfworld")
        if args.get("pointwise_build_data", False):
            explicit_task_ids_raw = args.get("aw_pointwise_task_ids")
            if explicit_task_ids_raw is not None:
                explicit_ids = _parse_int_list(explicit_task_ids_raw)
                if not explicit_ids:
                    parser.error("--aw-pointwise-task-ids must contain at least one task index.")
                adapter = AlfworldAdapter(args)
                items: list[dict[str, Any]] = []
                for idx in explicit_ids:
                    if idx < 0 or idx >= len(adapter.task_catalog):
                        parser.error(f"--aw-pointwise-task-ids: index {idx} out of range (total={len(adapter.task_catalog)}).")
                    row = adapter.task_catalog[idx]
                    items.append({"task_idx": int(idx), "task_name": str(row.get("task_name", f"task_{idx}"))})
                args["aw_pointwise_items"] = items
                args["aw_pointwise_exclude_task_ids"] = []
            else:
                if args.get("aw_pointwise_exclude_task_ids") is not None:
                    aw_excluded = _parse_int_list(args["aw_pointwise_exclude_task_ids"])
                elif args.get("aw_src_task_ids") is not None:
                    aw_excluded = _parse_int_list(args["aw_src_task_ids"])
                else:
                    aw_excluded = []
                args["aw_pointwise_exclude_task_ids"] = [int(x) for x in aw_excluded]
                args["aw_pointwise_items"] = _sample_alfworld_pointwise_items(args, args["aw_pointwise_exclude_task_ids"])
            args["aw_src_tasks"] = []
            args["src_tasks"] = [str(int(item["task_idx"])) for item in args["aw_pointwise_items"]]
            args["eval_tasks"] = []
        elif not args.get("sequential_alfworld_tasks", False):
            parser.error("alfworld currently supports sequential mode only. Please set --sequential-alfworld-tasks.")
        else:
            if args.get("aw_src_task_ids") is None:
                parser.error("--sequential-alfworld-tasks requires --aw-src-task-ids.")
            aw_src_tasks = _parse_int_list(args["aw_src_task_ids"])
            if not aw_src_tasks:
                parser.error("--aw-src-task-ids must have at least one task index.")
            args["aw_src_tasks"] = aw_src_tasks
            args["src_tasks"] = [str(x) for x in aw_src_tasks]
            args["eval_tasks"] = []
    elif dataset == "babyai":
        if args.get("babyai_jobs_dir") is None:
            args["babyai_jobs_dir"] = str(Path(__file__).resolve().parent / "jobs_bench_babyai")
        if args.get("pointwise_build_data", False):
            if int(args.get("max_step_idx", parser_default_max_step_idx)) == int(parser_default_max_step_idx):
                args["max_step_idx"] = 50
            if args.get("babyai_pointwise_candidate_level_ids") is not None:
                candidate_level_ids = _parse_int_list(args["babyai_pointwise_candidate_level_ids"])
            else:
                candidate_level_ids = list(range(1, 41))
            if not candidate_level_ids:
                parser.error("--babyai-pointwise-candidate-level-ids must provide at least one level id.")

            if args.get("babyai_pointwise_exclude_level_ids") is not None:
                excluded_level_ids = _parse_int_list(args["babyai_pointwise_exclude_level_ids"])
            elif args.get("babyai_level_ids") is not None:
                excluded_level_ids = _parse_int_list(args["babyai_level_ids"])
            else:
                excluded_level_ids = []

            args["babyai_pointwise_exclude_level_ids"] = [int(x) for x in excluded_level_ids]
            args["babyai_level_ids"] = _sample_babyai_pointwise_level_ids(
                args,
                candidate_level_ids=candidate_level_ids,
                excluded_level_ids=args["babyai_pointwise_exclude_level_ids"],
            )
            args["src_tasks"] = [str(x) for x in args["babyai_level_ids"]]
            args["eval_tasks"] = []
        elif not args.get("sequential_babyai_tasks", False):
            parser.error("babyai currently supports sequential mode only. Please set --sequential-babyai-tasks.")
        else:
            if args.get("babyai_level_ids") is None:
                parser.error("--sequential-babyai-tasks requires --babyai-level-ids.")
            ba_level_ids = _parse_int_list(args["babyai_level_ids"])
            if not ba_level_ids:
                parser.error("--babyai-level-ids must have at least one level index.")
            args["babyai_level_ids"] = ba_level_ids
            args["src_tasks"] = [str(x) for x in ba_level_ids]
            args["eval_tasks"] = []
    elif dataset == "webshop":
        if args.get("webshop_jobs_dir") is None:
            args["webshop_jobs_dir"] = str(Path(__file__).resolve().parent / "jobs_bench_webshop")
        label_path = Path(str(args.get("webshop_label_path", "")).strip()).expanduser()
        if args.get("pointwise_build_data", False):
            if args.get("webshop_pointwise_candidate_task_ids") is not None:
                candidate_task_ids = _parse_int_list(args["webshop_pointwise_candidate_task_ids"])
            else:
                if not label_path.exists():
                    parser.error(f"WebShop label file not found: {args.get('webshop_label_path')}")
                line_count = sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip())
                candidate_task_ids = list(range(line_count))

            if args.get("webshop_pointwise_exclude_task_ids") is not None:
                excluded_task_ids = _parse_int_list(args["webshop_pointwise_exclude_task_ids"])
            elif args.get("webshop_src_task_ids") is not None:
                excluded_task_ids = _parse_int_list(args["webshop_src_task_ids"])
            else:
                excluded_task_ids = []

            args["webshop_pointwise_exclude_task_ids"] = [int(x) for x in excluded_task_ids]
            args["webshop_task_ids"] = _sample_webshop_pointwise_task_ids(
                args,
                candidate_task_ids=candidate_task_ids,
                excluded_task_ids=args["webshop_pointwise_exclude_task_ids"],
            )
            args["src_tasks"] = [f"fixed_{int(x)}" for x in args["webshop_task_ids"]]
            args["eval_tasks"] = []
        elif not args.get("sequential_webshop_tasks", False):
            parser.error("webshop currently supports sequential mode only. Please set --sequential-webshop-tasks.")
        else:
            random_src_count = args.get("webshop_random_src_count")
            if random_src_count is not None and int(random_src_count) > 0 and args.get("webshop_src_task_ids") is None:
                # Randomly sample task ids from label file
                if not label_path.exists():
                    parser.error(f"WebShop label file not found: {args.get('webshop_label_path')}")
                line_count = sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip())
                rng_seed = int(args.get("seed", 0))
                rng = random.Random(rng_seed)
                count = min(int(random_src_count), line_count)
                ws_task_ids = sorted(rng.sample(range(line_count), count))
                print(f"[webshop] Randomly sampled {count} task ids (seed={rng_seed}): {ws_task_ids}", flush=True)
            elif args.get("webshop_src_task_ids") is not None:
                ws_task_ids = _parse_int_list(args["webshop_src_task_ids"])
            else:
                parser.error("--sequential-webshop-tasks requires --webshop-src-task-ids or --webshop-random-src-count.")
                ws_task_ids = []
            if not ws_task_ids:
                parser.error("--webshop-src-task-ids must have at least one task index.")
            args["webshop_task_ids"] = ws_task_ids
            args["src_tasks"] = [f"fixed_{int(x)}" for x in ws_task_ids]
            args["eval_tasks"] = []

    if args.get("pointwise_build_data", False) and dataset == "scienceworld":
        if args.get("frozen_memory_storage_root") == DEFAULT_FROZEN_MEMORY_STORAGE_ROOT:
            args["frozen_memory_storage_root"] = DEFAULT_FROZEN_MEMORY_STORAGE_ROOT_SCIENCEWORLD

    # Resolve API keys
    args["player_api_base"] = args["player_api_base"] or args["api_base"]
    args["player_api_key"] = args["player_api_key"] or args["api_key"]
    args["memory_api_base"] = args["memory_api_base"] or args["api_base"]
    args["memory_api_key"] = args["memory_api_key"] or args["api_key"]
    args["retrieval_api_base"] = args["retrieval_api_base"] or args["api_base"]
    args["retrieval_api_key"] = args["retrieval_api_key"] or args["api_key"]

    if args["run_name"] is None:
        ts = datetime.now().strftime("%m%d-%H%M")
        if args.get("pointwise_build_data", False):
            if dataset == "aime2025":
                dataset_part = f"aime2025-pointwise-{_safe_name(args['aime_config'])}-{_safe_name(args['aime_split'])}"
            elif dataset == "scienceworld":
                sw_seed = int(args.get("seed", 0) if args.get("sw_pointwise_random_seed") is None else args.get("sw_pointwise_random_seed"))
                sw_n = len(args.get("sw_pointwise_items", []))
                dataset_part = f"scienceworld-pointwise-rand{sw_seed}-n{sw_n}"
            else:
                dataset_part = f"{_safe_name(dataset)}-pointwise"
            args["run_name"] = (
                f"pointwise__{ts}__{dataset_part}__"
                f"topk{int(args.get('pointwise_top_k', 3))}"
            )
        else:
            if dataset == "scienceworld":
                if args.get("sequential_scienceworld_tasks", False):
                    src_parts = [
                        f"t{int(item['task_num'])}v{int(item['variation_idx'])}"
                        for item in args.get("sw_src_tasks", [])[:8]
                    ]
                    src_text = "-".join(src_parts) or "none"
                    dataset_part = f"scienceworld-seq-src{src_text}"
                else:
                    src_text = "-".join(str(x) for x in args["src_variations"])
                    eval_text = "-".join(str(x) for x in args["eval_variations"])
                    sw_task_name = f"task{args['task_num']}"
                    try:
                        tasks_file = Path(__file__).resolve().parent / "scienceworld" / "tasks.json"
                        if tasks_file.exists():
                            tasks = json.loads(tasks_file.read_text())
                            if 0 <= int(args["task_num"]) < len(tasks):
                                sw_task_name = str(tasks[int(args["task_num"])] .get("task_name", sw_task_name))
                    except Exception:
                        pass
                    dataset_part = f"scienceworld-{_safe_name(sw_task_name)}-src{src_text}-eval{eval_text}"
            elif dataset == "terminal_bench":
                src_text = "-".join(_safe_name(x) for x in args.get("src_tasks", [])[:2]) or "none"
                eval_text = "-".join(_safe_name(x) for x in args.get("eval_tasks", [])[:3]) or "none"
                dataset_part = f"terminal_bench-src{src_text}-eval{eval_text}"
            elif dataset == "aime2025":
                src_text = "-".join(_safe_name(x) for x in args.get("src_tasks", [])[:5]) or "none"
                dataset_part = f"aime2025-{_safe_name(args['aime_config'])}-src{src_text}"
            elif dataset == "alfworld":
                src_text = "-".join(str(x) for x in args.get("aw_src_tasks", [])[:10]) or "none"
                dataset_part = f"alfworld-seq-src{src_text}"
            elif dataset == "babyai":
                src_text = "-".join(str(x) for x in args.get("babyai_level_ids", [])[:10]) or "none"
                dataset_part = f"babyai-seq-lv{src_text}"
            elif dataset == "webshop":
                n_tasks = len(args.get("src_tasks", []))
                dataset_part = f"webshop-seq{n_tasks}"
            else:
                dataset_part = _safe_name(args["dataset"])

            args["run_name"] = (
                f"{_safe_name(args['memory_setting'])}__"
                f"{ts}__"
                f"{dataset_part}__"
                f"mem-{_safe_name(args['memory_model'])}__"
                f"player-{_safe_name(args['player_model'])}__"
                f"retr-{_safe_name(args['retrieval_model'])}"
            )
    if args["cell_id"] is None:
        if args.get("pointwise_build_data", False):
            if dataset == "aime2025":
                args["cell_id"] = (
                    f"aime-pointwise-{_safe_name(args['aime_config'])}-"
                    f"{_safe_name(args['aime_split'])}-topk{int(args.get('pointwise_top_k', 3))}"
                )
            elif dataset == "scienceworld":
                sw_seed = int(args.get("seed", 0) if args.get("sw_pointwise_random_seed") is None else args.get("sw_pointwise_random_seed"))
                sw_n = len(args.get("sw_pointwise_items", []))
                args["cell_id"] = f"sw-pointwise-rand{sw_seed}-n{sw_n}-topk{int(args.get('pointwise_top_k', 3))}"
            else:
                args["cell_id"] = f"{_safe_name(dataset)}-pointwise-topk{int(args.get('pointwise_top_k', 3))}"
        elif dataset == "scienceworld":
            if args.get("sequential_scienceworld_tasks", False):
                src_parts = [
                    f"t{int(item['task_num'])}v{int(item['variation_idx'])}"
                    for item in args.get("sw_src_tasks", [])[:8]
                ]
                src_text = "-".join(src_parts) or "none"
                args["cell_id"] = f"sw-seq-src{src_text}"
            else:
                src_text = "-".join(str(x) for x in args["src_variations"])
                eval_text = "-".join(str(x) for x in args["eval_variations"])
                args["cell_id"] = f"sw-task{args['task_num']}-src{src_text}-eval{eval_text}"
        elif dataset == "aime2025":
            src_text = "-".join(_safe_name(x) for x in args["src_tasks"][:5])
            args["cell_id"] = f"aime-{_safe_name(args['aime_config'])}-src{src_text}"
        elif dataset == "alfworld":
            src_text = "-".join(str(x) for x in args.get("aw_src_tasks", [])[:10]) or "none"
            args["cell_id"] = f"alfworld-seq-src{src_text}"
        elif dataset == "babyai":
            src_text = "-".join(str(x) for x in args.get("babyai_level_ids", [])[:10]) or "none"
            args["cell_id"] = f"babyai-seq-lv{src_text}"
        else:
            eval_text = "-".join(_safe_name(x) for x in args["eval_tasks"][:3])
            args["cell_id"] = f"{_safe_name(dataset)}-eval{eval_text}"
    args["num_workers"] = max(1, int(args.get("num_workers", 1)))
    return args


def main() -> None:
    args = parse_args()
    if args.get("pointwise_build_data", False):
        _validate_args(args)
        _run_pointwise_build_data(args)
    else:
        memory_settings = _resolve_runtime_memory_settings(str(args.get("memory_setting", "no_memory")))
        multi_framework = len(memory_settings) > 1
        base_run_name = str(args.get("run_name", "run"))
        base_cell_id = str(args.get("cell_id", "cell"))
        run_args_list: list[dict[str, Any]] = []
        for idx, setting in enumerate(memory_settings, start=1):
            run_args = copy.deepcopy(args)
            run_args["memory_setting"] = setting
            if multi_framework:
                suffix = _safe_name(setting)
                run_args["run_name"] = f"{base_run_name}__{suffix}"
                run_args["cell_id"] = f"{base_cell_id}__{suffix}"
                print(
                    f"[multi-framework] ({idx}/{len(memory_settings)}) run memory_setting={setting}",
                    flush=True,
                )
            _validate_args(run_args)
            run_args_list.append(run_args)

        num_workers = max(1, int(args.get("num_workers", 1)))
        if args.get("dataset") in ("alfworld", "babyai") and num_workers > 1:
            logger.warning(
                "dataset=%s detected thread-unsafe environment/runtime components; force num_workers=1 "
                "to avoid concurrent benchmark crashes.",
                args.get("dataset"),
            )
            num_workers = 1
        if num_workers <= 1 or len(run_args_list) <= 1:
            for run_args in run_args_list:
                _run_benchmark(run_args)
        else:
            with ThreadPoolExecutor(max_workers=min(num_workers, len(run_args_list))) as executor:
                futures = {
                    executor.submit(_run_benchmark, run_args): run_args["memory_setting"]
                    for run_args in run_args_list
                }
                for fut in as_completed(futures):
                    setting = futures[fut]
                    try:
                        fut.result()
                    except Exception as exc:
                        logger.error(f"multi-framework run failed for setting={setting}: {exc}")
                        raise


if __name__ == "__main__":
    main()
