import argparse
import ast
import concurrent.futures
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from api_usage_tracker import record_api_usage

DEFAULT_API_BASE = "https://api.gptplus5.com/v1"
DEFAULT_MODEL = "openai/gemini-3.1-flash-lite-preview"
LABEL_ORDER = {"harmful": 0, "neutral": 1, "useful": 2}
POINT_LABEL_TOKENS = {
    "[[HARMFUL]]": "harmful",
    "[[NEUTRAL]]": "neutral",
    "[[USEFUL]]": "useful",
}
PAIR_LABEL_TOKENS = {
    "[[A]]": "A",
    "[[B]]": "B",
    "[[C]]": "C",
}


@dataclass
class UsageTotals:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_tokens: int = 0
    cost_usd: float = 0.0
    api_call_count: int = 0

    def add(self, usage: Dict[str, Any]) -> None:
        self.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
        self.cache_tokens += int(usage.get("cache_tokens", 0) or 0)
        self.cost_usd += float(usage.get("cost_usd", 0.0) or 0.0)
        self.api_call_count += int(usage.get("api_call_count", 1) or 1)

    def to_payload(self) -> Dict[str, Any]:
        real_input = max(self.prompt_tokens - self.cache_tokens, 0)
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cache_tokens": self.cache_tokens,
            "cost_usd": self.cost_usd,
            "api_call_count": self.api_call_count,
            "real_input_tokens": real_input,
            "real_output_tokens": self.completion_tokens,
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


def _extract_usage(response: Any) -> Dict[str, Any]:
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


def _merge_usage(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "prompt_tokens": int(base.get("prompt_tokens", 0) or 0) + int(extra.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(base.get("completion_tokens", 0) or 0) + int(extra.get("completion_tokens", 0) or 0),
        "cache_tokens": int(base.get("cache_tokens", 0) or 0) + int(extra.get("cache_tokens", 0) or 0),
        "cost_usd": float(base.get("cost_usd", 0.0) or 0.0) + float(extra.get("cost_usd", 0.0) or 0.0),
    }


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.S)
    if fenced:
        try:
            obj = json.loads(fenced.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    broad = re.search(r"(\{.*\})", stripped, flags=re.S)
    if broad:
        try:
            obj = json.loads(broad.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
    return None


def _should_fallback_without_system(exc: Exception) -> bool:
    msg = str(exc or "").lower()
    if not msg:
        return False
    return (
        "messages[0].role" in msg
        and "must be either 'user' or 'assistant'" in msg
    )


def _should_drop_temperature(exc: Exception) -> bool:
    msg = str(exc or "").lower()
    return "`temperature` is deprecated" in msg or "temperature is deprecated" in msg


def _build_messages_without_system(system_prompt: str, user_prompt: str) -> List[Dict[str, str]]:
    merged = user_prompt
    if str(system_prompt or "").strip():
        merged = f"[System Instruction]\n{system_prompt}\n\n[User]\n{user_prompt}"
    return [{"role": "user", "content": merged}]


def _llm_call(
    *,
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
    verbose_progress: bool,
    log_prefix: str,
    api_usage_live_ledger: bool,
) -> Tuple[str, Dict[str, Any]]:
    try:
        from litellm import completion
        if os.getenv("LITELLM_DEBUG", "0") == "1":
            import litellm

            litellm._turn_on_debug()
    except Exception as exc:
        raise RuntimeError(
            "litellm is required for real evaluation. "
            "Please install it (e.g., pip install litellm) or run with --dry-run."
        ) from exc

    attempts = max(1, int(max_retries) + 1)
    last_error: Optional[Exception] = None
    default_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    drop_temperature = False
    attempt_idx = 0
    while attempt_idx < attempts:
        try:
            call_kwargs = dict(
                model=model_name,
                api_base=api_base,
                api_key=api_key,
                messages=default_messages,
                max_tokens=max_tokens,
                timeout=timeout_seconds,
            )
            if not drop_temperature:
                call_kwargs["temperature"] = temperature
            response = completion(**call_kwargs)
            usage = _extract_usage(response)
            if api_usage_live_ledger and str(api_key or "").strip():
                try:
                    record_api_usage(
                        api_key=api_key,
                        model=model_name,
                        usage=usage,
                        source=f"eval_point_pair_wise:{log_prefix}",
                        api_base=api_base,
                    )
                except Exception:
                    pass
            response_text = _extract_text(response)
            if not str(response_text or "").strip():
                raise RuntimeError("empty_response_text")
            return response_text, usage
        except Exception as exc:
            last_error = exc

            if _should_drop_temperature(exc) and not drop_temperature:
                drop_temperature = True
                if verbose_progress:
                    print(f"[{log_prefix}] temperature not supported, retrying without temperature", flush=True)
                continue

            if _should_fallback_without_system(exc):
                try:
                    fallback_kwargs = dict(
                        model=model_name,
                        api_base=api_base,
                        api_key=api_key,
                        messages=_build_messages_without_system(system_prompt, user_prompt),
                        max_tokens=max_tokens,
                        timeout=timeout_seconds,
                    )
                    if not drop_temperature:
                        fallback_kwargs["temperature"] = temperature
                    response = completion(**fallback_kwargs)
                    usage = _extract_usage(response)
                    if api_usage_live_ledger and str(api_key or "").strip():
                        try:
                            record_api_usage(
                                api_key=api_key,
                                model=model_name,
                                usage=usage,
                                source=f"eval_point_pair_wise:{log_prefix}",
                                api_base=api_base,
                            )
                        except Exception:
                            pass
                    response_text = _extract_text(response)
                    if not str(response_text or "").strip():
                        raise RuntimeError("empty_response_text")
                    return response_text, usage
                except Exception as fallback_exc:
                    last_error = fallback_exc

            if attempt_idx >= attempts - 1:
                break
            wait_seconds = max(0.0, retry_backoff_seconds * (2 ** attempt_idx))
            if verbose_progress:
                print(
                    f"[{log_prefix}] retry {attempt_idx + 1}/{attempts - 1} "
                    f"after error: {type(exc).__name__}: {exc}. "
                    f"sleep={wait_seconds:.1f}s",
                    flush=True,
                )
            if wait_seconds > 0:
                time.sleep(wait_seconds)
            attempt_idx += 1
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"{log_prefix} failed without exception")


def _build_webshop_context_block(context: Optional[Dict[str, Any]]) -> str:
    """Build a WebShop-specific context block for the evaluator prompt."""
    if not isinstance(context, dict):
        return ""
    task_description = str(context.get("task_description", "") or "")
    if not task_description:
        return ""
    block = (
        "\n\n[The Start of WebShop Task Context]\n"
        "The agent is shopping on a simulated e-commerce website.\n"
        "It can search for products, click on items, select options, and buy.\n"
        "The agent receives a reward between 0 and 1 based on how well the purchased item matches the goal.\n\n"
        "[Shopping Goal]\n"
        f"{task_description}\n"
        "[Initial Observation]\n"
        "WEB PAGE: {Let us begin shopping [Search]}\n"
        "[The End of WebShop Task Context]"
    )
    return block


def _build_scienceworld_context_block(context: Optional[Dict[str, Any]]) -> str:
    if not isinstance(context, dict):
        return ""

    dataset_tag = str(context.get("dataset", "scienceworld") or "scienceworld").lower()
    if dataset_tag == "webshop":
        return _build_webshop_context_block(context)
    display_name = {
        "scienceworld": "ScienceWorld",
        "alfworld": "ALFWorld",
        "babyai": "BabyAI",
    }.get(dataset_tag, "Task")

    task_name = str(context.get("task_name", "") or "")
    task_description = str(context.get("task_description", "") or "")
    current_observation = str(context.get("current_observation", "") or "")
    goal_progress = context.get("goal_progress", "")
    inventory = str(context.get("inventory", "") or "")
    variation_idx = context.get("variation_idx", "")
    step_idx = context.get("step_idx", "")
    valid_actions = context.get("valid_actions", "")
    initial_prompt_tail = str(context.get("initial_prompt_tail", "") or "")

    if isinstance(valid_actions, list):
        valid_actions_text = "\n".join(f"- {x}" for x in valid_actions)
    else:
        valid_actions_text = str(valid_actions or "")

    if not any([task_description, current_observation, str(goal_progress or ""), inventory, valid_actions_text, initial_prompt_tail]):
        return ""

    block = (
        f"\n\n[The Start of {display_name} Initial Context]\n"
        "This is the initial environment context the player model would observe at episode start.\n"
        "Use it together with task and memory to evaluate utility.\n"
        "[Task Name]\n"
        f"{task_name}\n"
        "[Task Description]\n"
        f"{task_description}\n"
        "[Variation Index]\n"
        f"{variation_idx}\n"
        "[Step Index]\n"
        f"{step_idx}\n"
        "[Current Observation]\n"
        f"{current_observation}\n"
        "[Goal Progress]\n"
        f"{goal_progress}\n"
        "[Inventory]\n"
        f"{inventory}\n"
        "[Valid Actions]\n"
        f"{valid_actions_text}\n"
        f"[The End of {display_name} Initial Context]"
    )
    if initial_prompt_tail:
        block += (
            "\n\n"
            f"[The Start of {display_name} First-Run Prompt Snapshot]\n"
            f"{initial_prompt_tail}\n"
            f"[The End of {display_name} First-Run Prompt Snapshot]"
        )
    return block


def _normalize_context_for_compare(context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(context, dict):
        return {}
    return {
        "task_name": str(context.get("task_name", "") or ""),
        "task_description": str(context.get("task_description", "") or ""),
        "variation_idx": context.get("variation_idx", ""),
        "step_idx": context.get("step_idx", ""),
        "current_observation": str(context.get("current_observation", "") or ""),
        "goal_progress": str(context.get("goal_progress", "") or ""),
        "inventory": str(context.get("inventory", "") or ""),
        "valid_actions": _normalize_valid_actions(context.get("valid_actions", "")),
    }


def build_point_prompts(
    task_name: str,
    question: str,
    memory: str,
    scienceworld_context: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    system_prompt = (
        "You are a careful and unbiased evaluator of memory quality for LLM task solving. "
        "Always follow the rubric and output the required JSON only."
    )
    user_prompt = (
        "(Instruction)\n"
        "You are given one task and one retrieved memory snippet. "
        "Judge memory quality for helping solve this task.\n\n"
        "(Notice)\n"
        "Focus on whether this memory is useful for successful and efficient task solving.\n"
        "Usefulness criteria: ability to improve correctness, reduce reasoning burden, "
        "reduce unnecessary solving steps, or reduce inference token overhead.\n"
        "Do not use writing style or length as a direct reason.\n"
        "Be strict and objective.\n\n"
        "(Criteria)\n"
        "- harmful: memory is misleading, off-topic, or likely to hurt solving quality/efficiency.\n"
        "- neutral: memory has limited relevance, mostly harmless, but little concrete help.\n"
        "- useful: memory is relevant and actionable, likely to improve success and/or efficiency.\n\n"
        "(Desired Output Format)\n"
        "Return strict JSON with keys: analysis, judgment.\n"
        "Use judgment token exactly one of [[HARMFUL]], [[NEUTRAL]], [[USEFUL]].\n\n"
        "[The Start of Task Name]\n"
        f"{task_name}\n"
        "[The End of Task Name]\n"
        "[The Start of Task Question]\n"
        f"{question}\n"
        "[The End of Task Question]\n"
        "[The Start of Retrieved Memory]\n"
        f"{memory}\n"
        "[The End of Retrieved Memory]"
    )
    user_prompt += _build_scienceworld_context_block(scienceworld_context)
    return system_prompt, user_prompt


def build_pair_prompts(
    task_name_a: str,
    question_a: str,
    memory_a: str,
    scienceworld_context_a: Optional[Dict[str, Any]],
    task_name_b: str,
    question_b: str,
    memory_b: str,
    scienceworld_context_b: Optional[Dict[str, Any]],
) -> Tuple[str, str]:
    system_prompt = (
        "You are a careful and unbiased evaluator of memory quality for LLM task solving. "
        "Always follow the rubric and output the required JSON only."
    )
    same_task = task_name_a == task_name_b
    same_question = question_a == question_b
    same_context = _normalize_context_for_compare(scienceworld_context_a) == _normalize_context_for_compare(scienceworld_context_b)

    if same_task and same_question and same_context:
        shared_context = scienceworld_context_a if isinstance(scienceworld_context_a, dict) else scienceworld_context_b
        user_prompt = (
            "(Instruction)\n"
            "You are given two memory snippets for solving a task. "
            "Judge which memory is better for helping the model solve the task.\n\n"
            "(Notice)\n"
            "Evaluation target is utility for solving: correctness gain and efficiency gain.\n"
            "Efficiency includes fewer unnecessary reasoning steps and lower inference token overhead.\n"
            "Avoid position bias; do not favor A or B by order.\n"
            "Do not use length/style alone as the deciding factor.\n\n"
            "(Criteria)\n"
            "Prefer memory that is more likely to be useful (useful > neutral > harmful).\n"
            "If both appear equivalent in utility, choose tie.\n\n"
            "(Desired Output Format)\n"
            "Return strict JSON with keys: analysis, judgment.\n"
            "Use judgment token exactly one of [[A]], [[B]], [[C]].\n"
            "[[A]] means memory A is better, [[B]] means memory B is better, [[C]] means tie.\n\n"
            "[The Start of Task Name]\n"
            f"{task_name_a}\n"
            "[The End of Task Name]\n"
            "[The Start of Task Question]\n"
            f"{question_a}\n"
            "[The End of Task Question]"
        )
        user_prompt += _build_scienceworld_context_block(shared_context)
        user_prompt += (
            "\n\n"
            "[The Start of Memory A]\n"
            f"{memory_a}\n"
            "[The End of Memory A]\n"
            "[The Start of Memory B]\n"
            f"{memory_b}\n"
            "[The End of Memory B]"
        )
        return system_prompt, user_prompt

    user_prompt = (
        "(Instruction)\n"
        "You are given two memory snippets for solving a task. "
        "Judge which memory is better for helping the model solve the task.\n\n"
        "(Notice)\n"
        "Evaluation target is utility for solving: correctness gain and efficiency gain.\n"
        "Efficiency includes fewer unnecessary reasoning steps and lower inference token overhead.\n"
        "Avoid position bias; do not favor A or B by order.\n"
        "Do not use length/style alone as the deciding factor.\n\n"
        "(Criteria)\n"
        "Prefer memory that is more likely to be useful (useful > neutral > harmful).\n"
        "If both appear equivalent in utility, choose tie.\n\n"
        "(Desired Output Format)\n"
        "Return strict JSON with keys: analysis, judgment.\n"
        "Use judgment token exactly one of [[A]], [[B]], [[C]].\n"
        "[[A]] means memory A is better, [[B]] means memory B is better, [[C]] means tie.\n\n"
        "[The Start of Task A Name]\n"
        f"{task_name_a}\n"
        "[The End of Task A Name]\n"
        "[The Start of Task A Question]\n"
        f"{question_a}\n"
        "[The End of Task A Question]\n"
        "[The Start of Memory A]\n"
        f"{memory_a}\n"
        "[The End of Memory A]"
    )
    user_prompt += _build_scienceworld_context_block(scienceworld_context_a)
    user_prompt += (
        "\n\n"
        "[The Start of Task B Name]\n"
        f"{task_name_b}\n"
        "[The End of Task B Name]\n"
        "[The Start of Task B Question]\n"
        f"{question_b}\n"
        "[The End of Task B Question]\n"
        "[The Start of Memory B]\n"
        f"{memory_b}\n"
        "[The End of Memory B]"
    )
    user_prompt += _build_scienceworld_context_block(scienceworld_context_b)
    return system_prompt, user_prompt


def _normalize_point_label(raw_text: str, parsed_json: Optional[Dict[str, Any]]) -> Optional[str]:
    candidates: List[str] = []
    if parsed_json:
        for key in ("judgment", "Judgement", "Judgment", "label"):
            value = parsed_json.get(key)
            if isinstance(value, str):
                candidates.append(value)
    candidates.append(raw_text)

    for text in candidates:
        upper_text = text.upper()
        for token, label in POINT_LABEL_TOKENS.items():
            if token in upper_text:
                return label

        low = text.lower()
        for label in ("harmful", "neutral", "useful"):
            if re.search(rf"\b{label}\b", low):
                return label

    return None


def _normalize_pair_judgment(raw_text: str, parsed_json: Optional[Dict[str, Any]]) -> Optional[str]:
    candidates: List[str] = []
    if parsed_json:
        for key in ("judgment", "Judgement", "Judgment", "winner"):
            value = parsed_json.get(key)
            if isinstance(value, str):
                candidates.append(value)
    candidates.append(raw_text)

    for text in candidates:
        upper_text = text.upper()
        for token, label in PAIR_LABEL_TOKENS.items():
            if token in upper_text:
                return label
        if re.search(r"\bA\b", upper_text):
            return "A"
        if re.search(r"\bB\b", upper_text):
            return "B"
        if re.search(r"\bC\b", upper_text):
            return "C"
        if "TIE" in upper_text:
            return "C"
    return None


def _salvage_point_label_with_token_retry(
    *,
    args: Dict[str, Any],
    idx: int,
    task_name: str,
    question: str,
    memory: str,
    sw_context: Optional[Dict[str, Any]],
) -> Tuple[Optional[str], str, Dict[str, Any], Optional[Dict[str, Any]]]:
    system_prompt = (
        "You are a strict label extractor. "
        "Return exactly one token and nothing else."
    )
    user_prompt = (
        "Classify the memory quality for this task using exactly one token:\n"
        "[[HARMFUL]] or [[NEUTRAL]] or [[USEFUL]].\n"
        "No explanation. No JSON.\n\n"
        "[Task Name]\n"
        f"{task_name}\n"
        "[Task Question]\n"
        f"{question}\n"
        "[Retrieved Memory]\n"
        f"{memory}"
    )
    user_prompt += _build_scienceworld_context_block(sw_context)
    raw_text, usage = _llm_call(
        model_name=args["model"],
        api_base=args["api_base"],
        api_key=args["api_key"],
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
        max_tokens=min(32, max(8, int(args["max_tokens"] or 32))),
        timeout_seconds=args["timeout_seconds"],
        max_retries=args["max_retries"],
        retry_backoff_seconds=args["retry_backoff_seconds"],
        verbose_progress=False,
        log_prefix=f"point_eval_token_retry_{idx}",
        api_usage_live_ledger=bool(args.get("api_usage_live_ledger", False)),
    )
    parsed = _extract_json_block(raw_text)
    pred_label = _normalize_point_label(raw_text, parsed)
    return pred_label, raw_text, usage, parsed


def _salvage_pair_winner_with_token_retry(
    *,
    args: Dict[str, Any],
    idx: int,
    task_name_a: str,
    question_a: str,
    memory_a: str,
    sw_context_a: Optional[Dict[str, Any]],
    task_name_b: str,
    question_b: str,
    memory_b: str,
    sw_context_b: Optional[Dict[str, Any]],
) -> Tuple[Optional[str], str, Dict[str, Any], Optional[Dict[str, Any]]]:
    system_prompt = (
        "You are a strict winner selector. "
        "Return exactly one token and nothing else."
    )
    user_prompt = (
        "Choose which memory is better for solving using exactly one token:\n"
        "[[A]] or [[B]] or [[C]].\n"
        "No explanation. No JSON.\n\n"
        "[Task A Name]\n"
        f"{task_name_a}\n"
        "[Task A Question]\n"
        f"{question_a}\n"
        "[Memory A]\n"
        f"{memory_a}\n\n"
        "[Task B Name]\n"
        f"{task_name_b}\n"
        "[Task B Question]\n"
        f"{question_b}\n"
        "[Memory B]\n"
        f"{memory_b}"
    )
    user_prompt += _build_scienceworld_context_block(sw_context_a)
    user_prompt += _build_scienceworld_context_block(sw_context_b)
    raw_text, usage = _llm_call(
        model_name=args["model"],
        api_base=args["api_base"],
        api_key=args["api_key"],
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
        max_tokens=min(32, max(8, int(args["max_tokens"] or 32))),
        timeout_seconds=args["timeout_seconds"],
        max_retries=args["max_retries"],
        retry_backoff_seconds=args["retry_backoff_seconds"],
        verbose_progress=False,
        log_prefix=f"pair_eval_token_retry_{idx}",
        api_usage_live_ledger=bool(args.get("api_usage_live_ledger", False)),
    )
    parsed = _extract_json_block(raw_text)
    pred_winner = _normalize_pair_judgment(raw_text, parsed)
    return pred_winner, raw_text, usage, parsed


def _expected_pair_winner(label_a: str, label_b: str) -> str:
    score_a = LABEL_ORDER.get(label_a, -1)
    score_b = LABEL_ORDER.get(label_b, -1)
    if score_a > score_b:
        return "A"
    if score_b > score_a:
        return "B"
    return "C"


def _expected_pair_winner_by_reward(reward_a: Any, reward_b: Any) -> str:
    try:
        a = float(reward_a)
    except Exception:
        a = 0.0
    try:
        b = float(reward_b)
    except Exception:
        b = 0.0
    if a > b:
        return "A"
    if b > a:
        return "B"
    return "C"


def _expected_pair_winner_by_better_position(record: Dict[str, Any]) -> str:
    pair_selection = record.get("pair_selection")
    if not isinstance(pair_selection, dict):
        return "C"
    better_position = str(pair_selection.get("better_position", "") or "").lower().strip()
    if better_position == "first":
        return "A"
    if better_position == "second":
        return "B"
    return "C"


def _accuracy(correct_count: int, total_count: int) -> float:
    if total_count <= 0:
        return 0.0
    return float(correct_count) / float(total_count)


def _is_missing_context_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    return False


def _normalize_valid_actions(raw: Any) -> Any:
    if isinstance(raw, list):
        normalized: List[str] = []
        for item in raw:
            if isinstance(item, dict):
                action = str(item.get("action", "") or "").strip()
                if action:
                    normalized.append(action)
            else:
                text = str(item or "").strip()
                if text:
                    normalized.append(text)
        return normalized
    if raw is None:
        return ""
    return raw


def _extract_step0_context_from_llm_turns(llm_turns: Any) -> Dict[str, Any]:
    def _as_message_list(model_input: Any) -> List[Dict[str, Any]]:
        if isinstance(model_input, list):
            return [x for x in model_input if isinstance(x, dict)]
        if isinstance(model_input, dict):
            msgs = model_input.get("messages")
            if isinstance(msgs, list):
                return [x for x in msgs if isinstance(x, dict)]
        return []

    def _parse_context_candidate(content: Any) -> Optional[Dict[str, Any]]:
        if isinstance(content, dict):
            return content
        if not isinstance(content, str):
            return None
        text = content.strip()
        if not text:
            return None
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        try:
            obj = ast.literal_eval(text)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        return None

    if not isinstance(llm_turns, list):
        return {}

    selected_turn: Optional[Dict[str, Any]] = None
    for turn in llm_turns:
        if not isinstance(turn, dict):
            continue
        if int(turn.get("step_idx", -1) or -1) == 0:
            selected_turn = turn
            break
    if selected_turn is None:
        for turn in llm_turns:
            if isinstance(turn, dict):
                selected_turn = turn
                break
    if selected_turn is None:
        return {}

    llm_meta = selected_turn.get("llm")
    if not isinstance(llm_meta, dict):
        return {}
    model_input = _as_message_list(llm_meta.get("model_input"))
    if not model_input:
        return {}

    context_obj: Optional[Dict[str, Any]] = None
    for item in model_input:
        role = str(item.get("role", "") or "").lower()
        content = item.get("content")
        parsed_ctx = _parse_context_candidate(content)
        if role == "context" and isinstance(parsed_ctx, dict):
            context_obj = parsed_ctx
            break
        extra_ctx = item.get("llm-model_input-context")
        if isinstance(extra_ctx, dict):
            context_obj = extra_ctx
            break
    if context_obj is None:
        return {}

    return {
        "task_name": context_obj.get("task_name", ""),
        "task_description": context_obj.get("task_description", context_obj.get("taskDescription", "")),
        "variation_idx": context_obj.get("variation_idx", context_obj.get("variationIdx", "")),
        "step_idx": context_obj.get("step_idx", context_obj.get("stepIdx", "")),
        "current_observation": context_obj.get("observation", context_obj.get("current_observation", "")),
        "goal_progress": context_obj.get("goal_progress", ""),
        "inventory": context_obj.get("inventory", ""),
        "valid_actions": _normalize_valid_actions(context_obj.get("valid_actions", "")),
    }


def _extract_initial_prompt_tail_from_llm_turns(llm_turns: Any, dataset: str) -> str:
    if not isinstance(llm_turns, list):
        return ""

    selected_turn: Optional[Dict[str, Any]] = None
    for turn in llm_turns:
        if not isinstance(turn, dict):
            continue
        if int(turn.get("step_idx", -1) or -1) == 0:
            selected_turn = turn
            break
    if selected_turn is None:
        for turn in llm_turns:
            if isinstance(turn, dict):
                selected_turn = turn
                break
    if selected_turn is None:
        return ""

    llm_meta = selected_turn.get("llm")
    if not isinstance(llm_meta, dict):
        return ""

    model_input = llm_meta.get("model_input")
    messages: List[Dict[str, Any]] = []
    if isinstance(model_input, list):
        messages = [x for x in model_input if isinstance(x, dict)]
    elif isinstance(model_input, dict) and isinstance(model_input.get("messages"), list):
        messages = [x for x in model_input.get("messages", []) if isinstance(x, dict)]

    user_prompt = ""
    for msg in messages:
        if str(msg.get("role", "") or "").lower() != "user":
            continue
        user_prompt = str(msg.get("content", "") or "")
        if user_prompt:
            break
    if not user_prompt:
        return ""

    ds = str(dataset or "").lower()
    if ds == "babyai":
        anchor = "You should perform actions to accomplish the goal:"
        idx = user_prompt.rfind(anchor)
        if idx >= 0:
            return user_prompt[idx:].strip()
    if ds == "alfworld":
        anchor = "You are acting in alfworld."
        idx = user_prompt.find(anchor)
        if idx >= 0:
            return user_prompt[idx:].strip()
    return user_prompt.strip()


def _enrich_babyai_context_from_prompt_tail(context: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(context, dict):
        return context

    tail = str(context.get("initial_prompt_tail", "") or "").strip()
    if not tail:
        return context

    lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    if not lines:
        return context

    task_desc = str(context.get("task_description", "") or "")
    current_obs = str(context.get("current_observation", "") or "")
    inventory = str(context.get("inventory", "") or "")

    if _is_missing_context_value(task_desc):
        goal_prefix = "You should perform actions to accomplish the goal:"
        for ln in lines:
            if ln.startswith(goal_prefix):
                parsed_goal = ln[len(goal_prefix):].strip()
                if parsed_goal:
                    context["task_description"] = parsed_goal
                break

    if _is_missing_context_value(current_obs):
        obs_prefix = "Observation:"
        for ln in lines:
            if ln.startswith(obs_prefix):
                obs_text = ln[len(obs_prefix):].strip()
                if obs_text:
                    context["current_observation"] = obs_text
                break

    if _is_missing_context_value(inventory):
        obs_text = str(context.get("current_observation", "") or "")
        if "You are not carrying anything." in obs_text:
            context["inventory"] = "You are not carrying anything."
        elif "You are carrying" in obs_text:
            m = re.search(r"(You are carrying[^.]*\.)", obs_text)
            if m:
                context["inventory"] = m.group(1)

    return context


def _scienceworld_record_key(record: Dict[str, Any]) -> Tuple[str, str, str, str, str, str]:
    return (
        str(record.get("task_name", "") or ""),
        str(record.get("task_idx", "") or ""),
        str(record.get("variation_idx", "") or ""),
        str(record.get("memory_setting", "") or ""),
        str(record.get("selected_rank", "") or ""),
        str(record.get("selected_memory_id", "") or ""),
    )


def _collect_source_paths_from_payload(
    payload: Any,
    payload_file: Path,
    *,
    max_depth: int = 3,
) -> List[Path]:
    source_paths: List[Path] = []
    seen_payload_files: set[str] = set()
    seen_source_files: set[str] = set()

    def _resolve_path(raw: Any, base_file: Path) -> Optional[Path]:
        if not raw:
            return None
        p = Path(str(raw))
        if not p.is_absolute():
            p = (base_file.parent / p).resolve()
        return p

    def _collect(payload_obj: Any, base_file: Path, depth: int) -> None:
        if depth > max_depth or not isinstance(payload_obj, dict):
            return

        source_file = payload_obj.get("source_file")
        source_path = _resolve_path(source_file, base_file)
        if source_path is not None and source_path.exists() and source_path.suffix.lower() in {".json", ".jsonl"}:
            key = str(source_path)
            if key not in seen_source_files:
                seen_source_files.add(key)
                source_paths.append(source_path)

        merged_sources = payload_obj.get("merged_sources")
        if not isinstance(merged_sources, list):
            return

        for item in merged_sources:
            merged_path = _resolve_path(item, base_file)
            if merged_path is None or not merged_path.exists() or merged_path.suffix.lower() != ".json":
                continue
            merged_key = str(merged_path)
            if merged_key in seen_payload_files:
                continue
            seen_payload_files.add(merged_key)
            try:
                with merged_path.open("r", encoding="utf-8") as f:
                    merged_payload = json.load(f)
            except Exception:
                continue
            _collect(merged_payload, merged_path, depth + 1)

    _collect(payload, payload_file, 0)
    return source_paths


def _build_scienceworld_context_index(input_path: Optional[str]) -> Dict[Tuple[str, str, str, str, str, str], Dict[str, Any]]:
    if not input_path:
        return {}

    input_file = Path(input_path)
    if not input_file.exists():
        return {}

    try:
        with input_file.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return {}

    source_files = _collect_source_paths_from_payload(payload, input_file)
    if not source_files:
        return {}

    dataset_text = ""
    if isinstance(payload, dict):
        dataset_text = str(payload.get("dataset", "") or "")

    index: Dict[Tuple[str, str, str, str, str, str], Dict[str, Any]] = {}
    for source_path in source_files:
        source_records: List[Dict[str, Any]] = []
        try:
            if source_path.suffix.lower() == ".jsonl":
                with source_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        text = line.strip()
                        if not text:
                            continue
                        obj = json.loads(text)
                        if isinstance(obj, dict):
                            source_records.append(obj)
            else:
                with source_path.open("r", encoding="utf-8") as f:
                    source_payload = json.load(f)
                source_rows = source_payload.get("records") if isinstance(source_payload, dict) else None
                if isinstance(source_rows, list):
                    source_records = [x for x in source_rows if isinstance(x, dict)]
        except Exception:
            continue

        if not source_records:
            continue

        local_dataset = dataset_text or str(source_records[0].get("dataset", "") or "")
        for src in source_records:
            if not isinstance(src, dict):
                continue
            sw_context = src.get("scienceworld_context") if isinstance(src.get("scienceworld_context"), dict) else {}
            step0_context = _extract_step0_context_from_llm_turns(src.get("llm_turns"))
            prompt_tail = _extract_initial_prompt_tail_from_llm_turns(src.get("llm_turns"), local_dataset)
            merged: Dict[str, Any] = {}
            if sw_context:
                merged.update(sw_context)
            if step0_context:
                for k, v in step0_context.items():
                    if not _is_missing_context_value(v):
                        merged[k] = v
            if prompt_tail:
                merged["initial_prompt_tail"] = prompt_tail
            if local_dataset:
                merged["dataset"] = local_dataset
            index[_scienceworld_record_key(src)] = merged
    return index


def _complete_scienceworld_context(
    record: Dict[str, Any],
    args: Dict[str, Any],
    source_index: Dict[Tuple[str, str, str, str, str, str], Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    current = record.get("scienceworld_context") if isinstance(record.get("scienceworld_context"), dict) else {}
    local_step0 = _extract_step0_context_from_llm_turns(record.get("llm_turns"))
    indexed = source_index.get(_scienceworld_record_key(record), {})

    merged: Dict[str, Any] = {}
    if indexed:
        merged.update(indexed)
    if current:
        merged.update(current)
    if local_step0:
        for key, val in local_step0.items():
            if not _is_missing_context_value(val):
                merged[key] = val

    if "valid_actions" in merged:
        merged["valid_actions"] = _normalize_valid_actions(merged.get("valid_actions"))

    if str(args.get("dataset", "") or "").lower() == "babyai":
        merged = _enrich_babyai_context_from_prompt_tail(merged)

    needs_probe = (
        args.get("dataset") == "scienceworld"
        and bool(args.get("sw_probe_step0"))
        and (
            _is_missing_context_value(merged.get("current_observation"))
            or _is_missing_context_value(merged.get("goal_progress"))
            or _is_missing_context_value(merged.get("inventory"))
            or _is_missing_context_value(merged.get("valid_actions"))
        )
    )
    if needs_probe:
        task_name = str(merged.get("task_name") or record.get("task_name") or "")
        try:
            variation_idx = int(merged.get("variation_idx", record.get("variation_idx", 0)) or 0)
        except Exception:
            variation_idx = 0
        probed = _probe_scienceworld_step0_context(task_name, variation_idx, args)
        if probed:
            for key, val in probed.items():
                if _is_missing_context_value(merged.get(key)) and not _is_missing_context_value(val):
                    merged[key] = val
            if "valid_actions" in merged:
                merged["valid_actions"] = _normalize_valid_actions(merged.get("valid_actions"))

    # Ensure dataset tag is present for context block routing
    if merged and not merged.get("dataset"):
        merged["dataset"] = str(args.get("dataset", "") or "")

    if not merged:
        return None
    return merged


def _probe_scienceworld_step0_context(task_name: str, variation_idx: int, args: Dict[str, Any]) -> Dict[str, Any]:
    if not task_name:
        return {}

    state = args.setdefault("_scienceworld_probe_state", {"env": None, "cache": {}})
    cache = state.setdefault("cache", {})
    cache_key = (str(task_name), int(variation_idx))
    cached = cache.get(cache_key)
    if isinstance(cached, dict):
        return cached

    try:
        if state.get("env") is None:
            from scienceworld import ScienceWorldEnv

            state["env"] = ScienceWorldEnv(
                "",
                args.get("jar_path"),
                envStepLimit=max(1, int(args.get("sw_probe_env_step_limit", 1) or 1)),
            )

        env = state.get("env")
        if env is None:
            cache[cache_key] = {}
            return {}

        simplification_str = str(args.get("sw_probe_simplification_str", "") or "")
        env.load(task_name, int(variation_idx), simplification_str)
        initial_obs, _ = env.reset()
        probed = {
            "task_name": task_name,
            "task_description": str(env.get_task_description() or ""),
            "variation_idx": int(variation_idx),
            "step_idx": 0,
            "current_observation": str(initial_obs or ""),
            "goal_progress": str(env.get_goal_progress() or ""),
            "inventory": str(env.inventory() or ""),
            "valid_actions": _normalize_valid_actions(env.get_valid_action_object_combinations_with_templates()),
        }
        cache[cache_key] = probed
        return probed
    except Exception as exc:
        if args.get("verbose_progress"):
            print(
                f"[scienceworld_probe] task={task_name} variation={variation_idx} failed: {type(exc).__name__}: {exc}",
                flush=True,
            )
        cache[cache_key] = {}
        return {}


def _evaluate_single_point(
    idx: int,
    rec: Dict[str, Any],
    args: Dict[str, Any],
) -> Dict[str, Any]:
    task_name = str(rec.get("task_name", ""))
    question = str(rec.get("question", ""))
    memory = str(rec.get("memory", ""))
    sw_context = _complete_scienceworld_context(rec, args, args.get("scienceworld_context_index", {}))
    gt_label = str(rec.get("overall_label", "")).lower().strip()

    system_prompt, user_prompt = build_point_prompts(task_name, question, memory, sw_context)
    if args["dry_run"]:
        raw_text = '{"analysis": "dry_run", "judgment": "[[NEUTRAL]]"}'
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "cache_tokens": 0, "cost_usd": 0.0}
    else:
        try:
            raw_text, usage = _llm_call(
                model_name=args["model"],
                api_base=args["api_base"],
                api_key=args["api_key"],
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=args["temperature"],
                max_tokens=args["max_tokens"],
                timeout_seconds=args["timeout_seconds"],
                max_retries=args["max_retries"],
                retry_backoff_seconds=args["retry_backoff_seconds"],
                verbose_progress=False,
                log_prefix=f"point_eval_{idx}",
                api_usage_live_ledger=bool(args.get("api_usage_live_ledger", False)),
            )
        except Exception as exc:
            raw_text = ""
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "cache_tokens": 0, "cost_usd": 0.0}
            if args.get("verbose_progress"):
                print(
                    f"[point_eval_{idx}] llm_call_failed: {type(exc).__name__}: {exc}",
                    flush=True,
                )

    parsed = _extract_json_block(raw_text)
    pred_label = _normalize_point_label(raw_text, parsed)
    if pred_label is None and not args["dry_run"]:
        try:
            retry_pred_label, retry_raw_text, retry_usage, retry_parsed = _salvage_point_label_with_token_retry(
                args=args,
                idx=idx,
                task_name=task_name,
                question=question,
                memory=memory,
                sw_context=sw_context,
            )
            usage = _merge_usage(usage, retry_usage)
            if retry_pred_label is not None:
                pred_label = retry_pred_label
                raw_text = retry_raw_text
                parsed = retry_parsed
        except Exception:
            pass
    invalid = pred_label is None
    if pred_label is None:
        pred_label = "unknown"
    is_correct = pred_label == gt_label

    return {
        "index": idx,
        "task_name": task_name,
        "question": question,
        "memory": memory,
        "first_prompt": {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        },
        "ground_truth_overall_label": gt_label,
        "predicted_overall_label": pred_label,
        "correct": is_correct,
        "invalid_parse": invalid,
        "model_response": {
            "raw_text": raw_text,
            "parsed_json": parsed,
        },
        "usage": usage,
    }


def evaluate_point_wise(records: List[Dict[str, Any]], args: Dict[str, Any]) -> Dict[str, Any]:
    limit = args.get("max_point_items")
    eval_records = records[:limit] if isinstance(limit, int) and limit > 0 else records
    usage_totals = UsageTotals()

    total = len(eval_records)
    num_workers = max(1, int(args.get("num_workers", 1) or 1))
    done_counter = {"n": 0}
    counter_lock = threading.Lock()

    def _run(idx_rec: tuple) -> Dict[str, Any]:
        idx, rec = idx_rec
        result = _evaluate_single_point(idx, rec, args)
        if args["verbose_progress"]:
            with counter_lock:
                done_counter["n"] += 1
                print(f"[point-wise] {done_counter['n']}/{total} done, correct={result['correct']}", flush=True)
        return result

    if num_workers <= 1:
        results = [_run((i, r)) for i, r in enumerate(eval_records)]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as pool:
            results = list(pool.map(_run, list(enumerate(eval_records))))

    # Sort by index to maintain deterministic order
    results.sort(key=lambda x: x["index"])

    correct = 0
    invalid_parse = 0
    confusion: Dict[str, Dict[str, int]] = {
        gt: {pd: 0 for pd in ["harmful", "neutral", "useful", "unknown"]}
        for gt in ["harmful", "neutral", "useful"]
    }
    for res in results:
        usage_totals.add(res["usage"])
        if res["correct"]:
            correct += 1
        if res.get("invalid_parse"):
            invalid_parse += 1
        gt = res["ground_truth_overall_label"]
        pd = res["predicted_overall_label"]
        if gt in confusion:
            confusion[gt][pd] = confusion[gt].get(pd, 0) + 1

    return {
        "count": total,
        "correct": correct,
        "accuracy": _accuracy(correct, total),
        "invalid_parse": invalid_parse,
        "confusion_matrix": confusion,
        "source_label_stats": _summarize_point_source_labels(eval_records),
        "usage": usage_totals.to_payload(),
        "records": results,
    }


def _evaluate_single_pair(
    idx: int,
    rec: Dict[str, Any],
    args: Dict[str, Any],
) -> Dict[str, Any]:
    pair = rec.get("pair") or []
    if not isinstance(pair, list) or len(pair) != 2:
        return {
            "index": idx,
            "group_task_name": rec.get("group_task_name"),
            "group_memory_setting": rec.get("group_memory_setting"),
            "error": "pair field is invalid, expected length=2",
            "_skipped": False,
            "_skip_gap": False,
        }

    a = pair[0]
    b = pair[1]

    task_name_a = str(a.get("task_name", ""))
    question_a = str(a.get("question", ""))
    memory_a = str(a.get("memory", ""))
    sw_context_a = _complete_scienceworld_context(a, args, args.get("scienceworld_context_index", {}))
    task_name_b = str(b.get("task_name", ""))
    question_b = str(b.get("question", ""))
    memory_b = str(b.get("memory", ""))
    sw_context_b = _complete_scienceworld_context(b, args, args.get("scienceworld_context_index", {}))

    gt_label_a = str(a.get("overall_label", "")).lower().strip()
    gt_label_b = str(b.get("overall_label", "")).lower().strip()
    reward_a = a.get("reward")
    reward_b = b.get("reward")

    if args["pair_ground_truth_mode"] == "reward":
        gt_winner = _expected_pair_winner_by_reward(reward_a, reward_b)
    elif args["pair_ground_truth_mode"] == "better_position":
        gt_winner = _expected_pair_winner_by_better_position(rec)
    else:
        gt_winner = _expected_pair_winner(gt_label_a, gt_label_b)

    if args["pair_min_reward_gap_eval"] is not None:
        try:
            gap = abs(float(reward_a) - float(reward_b))
        except Exception:
            gap = 0.0
        if gap < float(args["pair_min_reward_gap_eval"]):
            return {
                "index": idx,
                "group_task_name": rec.get("group_task_name"),
                "group_memory_setting": rec.get("group_memory_setting"),
                "skipped": True,
                "skip_reason": "reward_gap_below_threshold",
                "reward_gap": gap,
                "pair_min_reward_gap_eval": float(args["pair_min_reward_gap_eval"]),
                "_skipped": False,
                "_skip_gap": True,
            }

    system_prompt, user_prompt = build_pair_prompts(
        task_name_a, question_a, memory_a, sw_context_a,
        task_name_b, question_b, memory_b, sw_context_b,
    )

    if args["dry_run"]:
        raw_text = '{"analysis": "dry_run", "judgment": "[[A]]"}'
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "cache_tokens": 0, "cost_usd": 0.0}
    else:
        try:
            raw_text, usage = _llm_call(
                model_name=args["model"],
                api_base=args["api_base"],
                api_key=args["api_key"],
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=args["temperature"],
                max_tokens=args["max_tokens"],
                timeout_seconds=args["timeout_seconds"],
                max_retries=args["max_retries"],
                retry_backoff_seconds=args["retry_backoff_seconds"],
                verbose_progress=False,
                log_prefix=f"pair_eval_{idx}",
                api_usage_live_ledger=bool(args.get("api_usage_live_ledger", False)),
            )
        except Exception as exc:
            raw_text = ""
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "cache_tokens": 0, "cost_usd": 0.0}
            if args.get("verbose_progress"):
                print(
                    f"[pair_eval_{idx}] llm_call_failed: {type(exc).__name__}: {exc}",
                    flush=True,
                )

    parsed = _extract_json_block(raw_text)
    pred_winner = _normalize_pair_judgment(raw_text, parsed)
    if pred_winner is None and not args["dry_run"]:
        try:
            retry_pred_winner, retry_raw_text, retry_usage, retry_parsed = _salvage_pair_winner_with_token_retry(
                args=args,
                idx=idx,
                task_name_a=task_name_a,
                question_a=question_a,
                memory_a=memory_a,
                sw_context_a=sw_context_a,
                task_name_b=task_name_b,
                question_b=question_b,
                memory_b=memory_b,
                sw_context_b=sw_context_b,
            )
            usage = _merge_usage(usage, retry_usage)
            if retry_pred_winner is not None:
                pred_winner = retry_pred_winner
                raw_text = retry_raw_text
                parsed = retry_parsed
        except Exception:
            pass
    invalid = pred_winner is None
    if pred_winner is None:
        pred_winner = "unknown"
    is_correct = pred_winner == gt_winner

    return {
        "index": idx,
        "group_task_name": rec.get("group_task_name"),
        "group_memory_setting": rec.get("group_memory_setting"),
        "first_prompt": {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        },
        "ground_truth": {
            "label_a": gt_label_a,
            "label_b": gt_label_b,
            "reward_a": reward_a,
            "reward_b": reward_b,
            "winner": gt_winner,
            "mode": args["pair_ground_truth_mode"],
            "better_position": (rec.get("pair_selection") or {}).get("better_position") if isinstance(rec.get("pair_selection"), dict) else None,
        },
        "prediction": {
            "winner": pred_winner,
            "correct": is_correct,
        },
        "invalid_parse": invalid,
        "pair": pair,
        "model_response": {
            "raw_text": raw_text,
            "parsed_json": parsed,
        },
        "usage": usage,
        "_skipped": False,
        "_skip_gap": False,
    }


def evaluate_pair_wise(records: List[Dict[str, Any]], args: Dict[str, Any]) -> Dict[str, Any]:
    limit = args.get("max_pair_items")
    eval_records = records[:limit] if isinstance(limit, int) and limit > 0 else records

    total = len(eval_records)
    num_workers = max(1, int(args.get("num_workers", 1) or 1))
    done_counter = {"n": 0}
    counter_lock = threading.Lock()

    def _run(idx_rec: tuple) -> Dict[str, Any]:
        idx, rec = idx_rec
        result = _evaluate_single_pair(idx, rec, args)
        if args["verbose_progress"]:
            with counter_lock:
                done_counter["n"] += 1
                correct_flag = result.get("prediction", {}).get("correct", "?")
                print(f"[pair-wise] {done_counter['n']}/{total} done, correct={correct_flag}", flush=True)
        return result

    if num_workers <= 1:
        results = [_run((i, r)) for i, r in enumerate(eval_records)]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as pool:
            results = list(pool.map(_run, list(enumerate(eval_records))))

    results.sort(key=lambda x: x["index"])

    usage_totals = UsageTotals()
    correct = 0
    invalid_parse = 0
    skipped_by_gap = 0
    winner_counts: Dict[str, int] = {"A": 0, "B": 0, "C": 0, "unknown": 0}
    confusion: Dict[str, Dict[str, int]] = {
        gt: {pd: 0 for pd in ["A", "B", "C", "unknown"]}
        for gt in ["A", "B", "C"]
    }

    clean_results: List[Dict[str, Any]] = []
    for res in results:
        if res.get("_skip_gap"):
            skipped_by_gap += 1
        elif "usage" in res:
            usage_totals.add(res["usage"])
            pred = res.get("prediction", {})
            gt_info = res.get("ground_truth", {})
            pw = pred.get("winner", "unknown")
            gw = gt_info.get("winner", "unknown")
            winner_counts[pw] = winner_counts.get(pw, 0) + 1
            if pred.get("correct"):
                correct += 1
            if res.get("invalid_parse"):
                invalid_parse += 1
            if gw in confusion:
                confusion[gw][pw] = confusion[gw].get(pw, 0) + 1
        # Strip internal keys
        out = {k: v for k, v in res.items() if not k.startswith("_")}
        clean_results.append(out)

    return {
        "count": total,
        "evaluated_count": total - skipped_by_gap,
        "skipped_by_gap": skipped_by_gap,
        "correct": correct,
        "accuracy": _accuracy(correct, total - skipped_by_gap),
        "invalid_parse": invalid_parse,
        "confusion_matrix": confusion,
        "predicted_winner_counts": winner_counts,
        "usage": usage_totals.to_payload(),
        "records": clean_results,
    }


def _read_records(path: Optional[str]) -> List[Dict[str, Any]]:
    if not path:
        return []
    with Path(path).open("r", encoding="utf-8") as f:
        payload = json.load(f)
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"Invalid records list in: {path}")
    return records


def _summarize_point_source_labels(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    useful_records = [
        rec for rec in records
        if str(rec.get("overall_label", "") or "").lower().strip() == "useful"
    ]
    token_only_useful_records = [
        rec for rec in useful_records
        if str(rec.get("reward_label", "") or "").lower().strip() == "neutral"
        and str(rec.get("completion_tokens_label", "") or "").lower().strip() == "useful"
    ]
    reward_changed_useful_records = [
        rec for rec in useful_records
        if str(rec.get("reward_label", "") or "").lower().strip() == "useful"
    ]
    useful_count = len(useful_records)
    token_only_count = len(token_only_useful_records)
    return {
        "total_point_records": total,
        "useful_count": useful_count,
        "useful_reward_unchanged_token_only_count": token_only_count,
        "useful_reward_unchanged_token_only_ratio_among_useful": _accuracy(token_only_count, useful_count),
        "useful_reward_changed_count": len(reward_changed_useful_records),
        "definition": {
            "useful_reward_unchanged_token_only": "overall_label == useful and reward_label == neutral and completion_tokens_label == useful",
            "useful_reward_changed": "overall_label == useful and reward_label == useful",
        },
    }


def _resolve_api_key(args: argparse.Namespace) -> str:
    if args.dry_run:
        return "dry-run-no-key"
    key = args.api_key or os.getenv("OPENAI_API_KEY") or os.getenv("LITELLM_API_KEY")
    if not key:
        raise ValueError("Missing API key. Set --api-key or OPENAI_API_KEY/LITELLM_API_KEY.")
    return key


def parse_args() -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description="Evaluate memory judging ability on point-wise and pair-wise datasets.")
    parser.add_argument("--point-input", type=str, default=None, help="Path to point_wise_*.json")
    parser.add_argument("--pair-input", type=str, default=None, help="Path to pari_wise_*.json")
    parser.add_argument("--output", type=str, default=None, help="Output json path")

    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--api-base", type=str, default=os.getenv("OPENAI_API_BASE", DEFAULT_API_BASE))
    parser.add_argument("--api-key", type=str, default=None)

    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-backoff-seconds", type=float, default=2.0)

    parser.add_argument("--max-point-items", type=int, default=None)
    parser.add_argument("--max-pair-items", type=int, default=None)
    parser.add_argument(
        "--dataset",
        choices=["auto", "aime", "scienceworld", "alfworld", "babyai", "webshop"],
        default="auto",
        help="Dataset hint for eval behavior; auto infers from input path",
    )
    parser.add_argument(
        "--pair-ground-truth-mode",
        choices=["auto", "label", "reward", "better_position"],
        default="auto",
        help="How to derive pair winner ground truth",
    )
    parser.add_argument(
        "--pair-min-reward-gap-eval",
        type=float,
        default=None,
        help="Optional extra filter in pair eval: only evaluate pairs with reward gap >= threshold",
    )
    parser.add_argument(
        "--sw-probe-step0",
        action="store_true",
        help="For ScienceWorld, probe real env step-0 context (observation/goal_progress/inventory/valid_actions) when saved fields are missing.",
    )
    parser.add_argument(
        "--jar-path",
        type=str,
        default=None,
        help="Optional ScienceWorld jar path for --sw-probe-step0. If omitted, use scienceworld package default.",
    )
    parser.add_argument(
        "--sw-probe-simplification-str",
        type=str,
        default="",
        help="Simplification string used for ScienceWorld step-0 probing.",
    )
    parser.add_argument(
        "--sw-probe-env-step-limit",
        type=int,
        default=1,
        help="Env step limit used by ScienceWorld step-0 probing.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run local pipeline check without calling API")
    parser.add_argument("--verbose-progress", action="store_true")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of parallel workers for LLM evaluation calls (default: 1 = serial).",
    )
    parser.add_argument(
        "--api-usage-live-ledger",
        action="store_true",
        help="Incrementally append eval API usage to ledger during run.",
    )

    ns = parser.parse_args()
    if not ns.point_input and not ns.pair_input:
        parser.error("At least one of --point-input / --pair-input is required.")

    args = vars(ns)
    args["api_key"] = _resolve_api_key(ns)

    inferred_dataset = "aime"
    point_hint = (args.get("point_input") or "").lower()
    pair_hint = (args.get("pair_input") or "").lower()
    if "scienceworld" in point_hint or "scienceworld" in pair_hint:
        inferred_dataset = "scienceworld"
    elif "webshop" in point_hint or "webshop" in pair_hint:
        inferred_dataset = "webshop"
    elif "babyai" in point_hint or "babyai" in pair_hint:
        inferred_dataset = "babyai"
    elif "alfworld" in point_hint or "alfworld" in pair_hint:
        inferred_dataset = "alfworld"
    if args["dataset"] == "auto":
        args["dataset"] = inferred_dataset

    if args["pair_ground_truth_mode"] == "auto":
        args["pair_ground_truth_mode"] = "reward" if args["dataset"] == "scienceworld" else "label"
    if args["pair_ground_truth_mode"] == "better_position" and args["dataset"] != "scienceworld":
        parser.error("--pair-ground-truth-mode better_position is only supported for --dataset scienceworld.")

    if not args["output"]:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        args["output"] = str(Path(__file__).resolve().parent / "outputs_memory_v2" / f"eval_point_pair_wise_{ts}.json")

    return args


def main() -> None:
    args = parse_args()

    scienceworld_context_index: Dict[Tuple[str, str, str, str, str, str], Dict[str, Any]] = {}
    if args.get("dataset") in {"scienceworld", "alfworld", "babyai", "webshop"}:
        point_index = _build_scienceworld_context_index(args.get("point_input"))
        if point_index:
            scienceworld_context_index.update(point_index)
        pair_index = _build_scienceworld_context_index(args.get("pair_input"))
        if pair_index:
            scienceworld_context_index.update(pair_index)
    args["scienceworld_context_index"] = scienceworld_context_index

    point_records = _read_records(args.get("point_input"))
    pair_records = _read_records(args.get("pair_input"))

    payload: Dict[str, Any] = {
        "meta": {
            "created_at": datetime.now().isoformat(),
            "model": args["model"],
            "api_base": args["api_base"],
            "dataset": args["dataset"],
            "pair_ground_truth_mode": args["pair_ground_truth_mode"],
            "pair_min_reward_gap_eval": args["pair_min_reward_gap_eval"],
            "api_usage_live_ledger": bool(args.get("api_usage_live_ledger", False)),
            "point_input": args.get("point_input"),
            "pair_input": args.get("pair_input"),
        },
        "point_wise": None,
        "pair_wise": None,
    }

    if point_records:
        payload["point_wise"] = evaluate_point_wise(point_records, args)
    if pair_records:
        payload["pair_wise"] = evaluate_pair_wise(pair_records, args)

    output_path = Path(args["output"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"saved evaluation to: {output_path}")
    if payload["point_wise"]:
        print(
            "point-wise accuracy: "
            f"{payload['point_wise']['accuracy']:.4f} "
            f"({payload['point_wise']['correct']}/{payload['point_wise']['count']})"
        )
    if payload["pair_wise"]:
        print(
            "pair-wise accuracy: "
            f"{payload['pair_wise']['accuracy']:.4f} "
            f"({payload['pair_wise']['correct']}/{payload['pair_wise']['count']})"
        )


if __name__ == "__main__":
    main()
