import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_HISTORY_CONTEXT_CACHE: Dict[str, Dict[str, Any]] = {}


def _extract_completion_tokens(record: Dict[str, Any]) -> Any:
    token_usage = record.get("token_usage") or {}
    player = token_usage.get("player") or {}
    return player.get("completion_tokens")


def _extract_reward(record: Dict[str, Any]) -> float:
    value = record.get("reward", 0.0)
    try:
        return float(value)
    except Exception:
        return 0.0


def _build_utility(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {"name": "reward", "value": record.get("reward")},
        {"name": "completion_tokens", "value": _extract_completion_tokens(record)},
    ]


def _extract_context_from_history_file(history_file: str) -> Dict[str, Any]:
    if not history_file:
        return {}
    if history_file in _HISTORY_CONTEXT_CACHE:
        return _HISTORY_CONTEXT_CACHE[history_file]

    path = Path(history_file)
    if not path.exists():
        _HISTORY_CONTEXT_CACHE[history_file] = {}
        return {}

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        _HISTORY_CONTEXT_CACHE[history_file] = {}
        return {}

    if not isinstance(payload, dict):
        _HISTORY_CONTEXT_CACHE[history_file] = {}
        return {}

    episode = payload.get("0")
    if not isinstance(episode, dict):
        episode = next((v for v in payload.values() if isinstance(v, dict)), {})
    history_root = episode.get("history") if isinstance(episode, dict) else {}
    if not isinstance(history_root, dict):
        history_root = {}

    steps = history_root.get("history") if isinstance(history_root.get("history"), list) else []
    first_step = steps[0] if steps and isinstance(steps[0], dict) else {}

    context = {
        "task_description": str(history_root.get("taskDescription", "") or ""),
        "current_observation": str(first_step.get("observation", "") or ""),
        "goal_progress": history_root.get("goalProgress")
        or history_root.get("goal_progress")
        or first_step.get("goalProgress")
        or first_step.get("goal_progress")
        or "",
        "inventory": str(first_step.get("inventory", "") or ""),
        "valid_actions": history_root.get("validActions")
        or history_root.get("valid_actions")
        or first_step.get("validActions")
        or first_step.get("valid_actions")
        or "",
        "source_history_file": history_file,
    }
    _HISTORY_CONTEXT_CACHE[history_file] = context
    return context


def _resolve_question_and_context(record: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    question = str(record.get("question", "") or "")
    history_file = str(record.get("scienceworld_history_file", "") or "")
    context = _extract_context_from_history_file(history_file)
    task_desc = str(context.get("task_description", "") or "")
    if task_desc:
        return task_desc, context
    return question, context


def _compact_record(record: Dict[str, Any]) -> Dict[str, Any]:
    question, sw_context = _resolve_question_and_context(record)

    # For webshop (and similar datasets without scienceworld_history_file),
    # fall back to task_description from the record itself.
    task_desc = sw_context.get("task_description", "")
    if not task_desc:
        task_desc = str(record.get("task_description", "") or "")
    if task_desc and question == str(record.get("question", "") or ""):
        # Use task_description as question when original question is just task_name
        raw_question = str(record.get("question", "") or "")
        raw_task_name = str(record.get("task_name", "") or "")
        if raw_question == raw_task_name or not raw_question:
            question = task_desc

    return {
        "task_name": record.get("task_name"),
        "task_idx": record.get("task_idx"),
        "variation_idx": record.get("variation_idx"),
        "memory_setting": record.get("memory_setting"),
        "selected_rank": record.get("selected_rank"),
        "selected_memory_id": record.get("selected_memory_id"),
        "question": question,
        "scienceworld_context": {
            "task_description": task_desc or sw_context.get("task_description", ""),
            "current_observation": sw_context.get("current_observation", ""),
            "goal_progress": sw_context.get("goal_progress", ""),
            "inventory": sw_context.get("inventory", ""),
            "valid_actions": sw_context.get("valid_actions", ""),
            "source_history_file": sw_context.get("source_history_file", ""),
        },
        "memory": record.get("selected_memory_content"),
        "reward": _extract_reward(record),
        "utility": _build_utility(record),
        "reward_label": record.get("reward_label"),
        "completion_tokens_label": record.get("completion_tokens_label"),
        "overall_label": record.get("overall_label"),
    }


def _group_key(record: Dict[str, Any]) -> Tuple[Any, Any]:
    return (
        record.get("task_name"),
        record.get("memory_setting"),
        record.get("variation_idx"),
    )


def _label_rank(label: Any) -> int:
    order = {"harmful": 0, "neutral": 1, "useful": 2}
    return order.get(str(label), -1)


def build_point_wise(
    records: List[Dict[str, Any]],
    *,
    balanced_by_label: bool,
    balance_seed: Optional[int],
    target_count_per_label: Optional[int],
) -> List[Dict[str, Any]]:
    memory_records = [
        rec
        for rec in records
        if rec.get("memory_setting") not in (None, "", "no_memory")
    ]

    if not balanced_by_label:
        return [_compact_record(rec) for rec in memory_records]

    target_labels = ["useful", "neutral", "harmful"]
    by_label: Dict[str, List[Dict[str, Any]]] = {k: [] for k in target_labels}
    for rec in memory_records:
        label = str(rec.get("overall_label", "") or "")
        if label in by_label:
            by_label[label].append(rec)

    min_count = min(len(by_label[k]) for k in target_labels)
    if target_count_per_label is not None:
        min_count = min(min_count, max(0, int(target_count_per_label)))
    if min_count <= 0:
        return []

    rng = random.Random(balance_seed)
    sampled: List[Dict[str, Any]] = []
    for label in target_labels:
        pool = list(by_label[label])
        rng.shuffle(pool)
        sampled.extend(pool[:min_count])

    rng.shuffle(sampled)
    return [_compact_record(rec) for rec in sampled]


def _build_pair_wise_changed_groups_balanced(
    records: List[Dict[str, Any]],
    *,
    shuffle_seed: Optional[int],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    memory_records = _memory_records(records)
    grouped: Dict[Tuple[Any, Any], List[Dict[str, Any]]] = defaultdict(list)
    for rec in memory_records:
        grouped[_group_key(rec)].append(rec)

    changed_groups = 0
    diff_pairs: List[Tuple[Tuple[Any, Any, Any], Dict[str, Any], Dict[str, Any], str, float]] = []
    same_pairs: List[Tuple[Tuple[Any, Any, Any], Dict[str, Any], Dict[str, Any], str, float]] = []

    for key in sorted(grouped.keys(), key=lambda x: (str(x[0]), str(x[1]), str(x[2]))):
        group_records = grouped[key]
        labels_in_group = {str(rec.get("overall_label", "") or "") for rec in group_records}
        group_has_label_diff = len(labels_in_group) >= 2
        if group_has_label_diff:
            changed_groups += 1

        n = len(group_records)
        for i in range(n):
            for j in range(i + 1, n):
                left = group_records[i]
                right = group_records[j]
                label_left = str(left.get("overall_label", "") or "")
                label_right = str(right.get("overall_label", "") or "")
                gap = abs(_extract_reward(left) - _extract_reward(right))
                if label_left == label_right:
                    if not group_has_label_diff:
                        same_pairs.append((key, left, right, "same_label", gap))
                    continue

                rank_left = _label_rank(label_left)
                rank_right = _label_rank(label_right)
                if rank_left > rank_right:
                    better, worse = left, right
                elif rank_right > rank_left:
                    better, worse = right, left
                else:
                    continue
                if group_has_label_diff:
                    diff_pairs.append((key, better, worse, "different_label", gap))

    rng = random.Random(shuffle_seed)
    rng.shuffle(diff_pairs)

    # Enforce strict balance among A/B/C categories:
    # A: better label in first position, B: better label in second position, C: same-label pairs.
    # Target per category must be identical.
    target_count = min(len(diff_pairs) // 2, len(same_pairs))
    a_pairs = diff_pairs[:target_count]
    b_pairs = diff_pairs[target_count:target_count * 2]

    pair_wise: List[Dict[str, Any]] = []

    def _append_pair(
        key: Tuple[Any, Any, Any],
        first: Dict[str, Any],
        second: Dict[str, Any],
        criterion: str,
        gap: float,
        better_position: str,
    ) -> None:
        pair_wise.append(
            {
                "group_task_name": key[0],
                "group_memory_setting": key[1],
                "group_variation_idx": key[2],
                "pair_selection": {
                    "criterion": criterion,
                    "reward_gap": gap,
                    "better_position": better_position,
                    "shuffle_seed": shuffle_seed,
                },
                "pair": [_compact_record(first), _compact_record(second)],
            }
        )

    for key, better, worse, criterion, gap in a_pairs:
        _append_pair(key, better, worse, criterion, gap, "first")
    for key, better, worse, criterion, gap in b_pairs:
        _append_pair(key, worse, better, criterion, gap, "second")

    c_count = target_count
    rng.shuffle(same_pairs)
    c_pairs = same_pairs[:c_count]
    for key, left, right, criterion, gap in c_pairs:
        _append_pair(key, left, right, criterion, gap, "same")

    stats = {
        "total_groups": len(grouped),
        "changed_groups": changed_groups,
        "different_label_pair_candidates": len(diff_pairs),
        "same_label_pair_candidates_from_unchanged_groups": len(same_pairs),
        "A_better_first_count": len(a_pairs),
        "B_better_second_count": len(b_pairs),
        "AB_total_count": len(a_pairs) + len(b_pairs),
        "strict_balanced_target_count": target_count,
        "C_same_label_count": len(c_pairs),
        "final_pair_count": len(pair_wise),
    }
    return pair_wise, stats


def build_pair_wise(
    records: List[Dict[str, Any]],
    *,
    pair_mode: str,
    min_reward_gap: float,
    shuffle_pair_order: bool,
    shuffle_seed: Optional[int],
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    if pair_mode == "changed_groups_balanced":
        pair_wise, stats = _build_pair_wise_changed_groups_balanced(
            records,
            shuffle_seed=shuffle_seed,
        )
        return pair_wise, stats

    pair_wise = _build_pair_wise_basic(
        records,
        pair_mode=pair_mode,
        min_reward_gap=min_reward_gap,
        shuffle_pair_order=shuffle_pair_order,
        shuffle_seed=shuffle_seed,
    )
    return pair_wise, None


def _memory_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        rec
        for rec in records
        if rec.get("memory_setting") not in (None, "", "no_memory")
    ]


def _pick_pair_from_group(group_records: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    by_label: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for rec in group_records:
        by_label[rec.get("overall_label")].append(rec)

    labels = list(by_label.keys())
    if len(labels) < 2:
        raise ValueError("group does not contain different overall_label")

    first = by_label[labels[0]][0]
    second = by_label[labels[1]][0]
    return first, second


def _pick_max_reward_gap_pair(group_records: List[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], float]:
    if len(group_records) < 2:
        return None, None, 0.0
    sorted_records = sorted(group_records, key=_extract_reward, reverse=True)
    best = sorted_records[0]
    worst = sorted_records[-1]
    gap = _extract_reward(best) - _extract_reward(worst)
    return best, worst, gap


def _build_pair_wise_basic(
    records: List[Dict[str, Any]],
    *,
    pair_mode: str,
    min_reward_gap: float,
    shuffle_pair_order: bool,
    shuffle_seed: Optional[int],
) -> List[Dict[str, Any]]:
    memory_records = _memory_records(records)
    rng = random.Random(shuffle_seed)

    grouped: Dict[Tuple[Any, Any], List[Dict[str, Any]]] = defaultdict(list)
    for rec in memory_records:
        grouped[_group_key(rec)].append(rec)

    pair_wise: List[Dict[str, Any]] = []
    for key in sorted(grouped.keys(), key=lambda x: (str(x[0]), str(x[1]))):
        group_records = grouped[key]
        if pair_mode == "label_diff":
            unique_labels = {rec.get("overall_label") for rec in group_records}
            if len(unique_labels) < 2:
                continue
            left, right = _pick_pair_from_group(group_records)
            gap = abs(_extract_reward(left) - _extract_reward(right))
            criterion = "label_diff"
        else:
            left, right, gap = _pick_max_reward_gap_pair(group_records)
            if left is None or right is None:
                continue
            if gap < float(min_reward_gap):
                continue
            criterion = "reward_gap"

        if shuffle_pair_order and rng.random() < 0.5:
            left, right = right, left

        pair_wise.append(
            {
                "group_task_name": key[0],
                "group_memory_setting": key[1],
                "group_variation_idx": key[2],
                "pair_selection": {
                    "criterion": criterion,
                    "reward_gap": gap,
                    "min_reward_gap": float(min_reward_gap),
                    "shuffle_pair_order": shuffle_pair_order,
                    "shuffle_seed": shuffle_seed,
                },
                "pair": [_compact_record(left), _compact_record(right)],
            }
        )

    return pair_wise


def _group_reward_gap_stats(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    grouped: Dict[Tuple[Any, Any, Any], List[Dict[str, Any]]] = defaultdict(list)
    for rec in _memory_records(records):
        grouped[_group_key(rec)].append(rec)

    max_gaps: List[float] = []
    for _, recs in grouped.items():
        if len(recs) < 2:
            continue
        _, _, gap = _pick_max_reward_gap_pair(recs)
        max_gaps.append(float(gap))

    thresholds = [10, 20, 30, 40, 50]
    by_threshold = {str(t): sum(1 for x in max_gaps if x >= t) for t in thresholds}
    avg_gap = (sum(max_gaps) / len(max_gaps)) if max_gaps else 0.0
    return {
        "group_count": len(grouped),
        "group_with_pairs": len(max_gaps),
        "avg_max_gap": avg_gap,
        "pairs_if_threshold_ge": by_threshold,
        "recommended_min_reward_gap": 30.0,
    }


def _dataset_name(records: List[Dict[str, Any]], fallback: str) -> str:
    if not records:
        return fallback
    value = records[0].get("dataset")
    return str(value) if value else fallback


def _load_records_from_input(input_path: Path) -> List[Dict[str, Any]]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix == ".jsonl":
        records: List[Dict[str, Any]] = []
        with input_path.open("r", encoding="utf-8") as f:
            for line in f:
                text = line.strip()
                if not text:
                    continue
                obj = json.loads(text)
                if isinstance(obj, dict):
                    records.append(obj)
        return records

    with input_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict):
        rows = payload.get("records")
        if not isinstance(rows, list):
            raise ValueError("Input JSON missing list field: records")
        return [x for x in rows if isinstance(x, dict)]

    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]

    raise ValueError("Unsupported input format: expected JSONL, JSON object with records, or JSON list")


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert pointwise results to point-wise and pair-wise datasets (AIME/ScienceWorld/ALFWorld/BabyAI)."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input file: JSONL point_wise.jsonl, JSON list, or JSON object with records field.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory to save converted files")
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="Override dataset name in output filename; default from input records[0].dataset",
    )
    parser.add_argument(
        "--pair-mode",
        choices=["auto", "label_diff", "reward_gap", "changed_groups_balanced"],
        default="auto",
        help="Pair construction strategy. auto: scienceworld->changed_groups_balanced, others->label_diff",
    )
    parser.add_argument(
        "--min-reward-gap",
        type=float,
        default=30.0,
        help="Only for reward_gap mode: minimum reward difference required for a pair",
    )
    parser.add_argument(
        "--shuffle-pair-order",
        dest="shuffle_pair_order",
        action="store_true",
        default=True,
        help="Randomly swap A/B order in each pair (default: enabled)",
    )
    parser.add_argument(
        "--no-shuffle-pair-order",
        dest="shuffle_pair_order",
        action="store_false",
        help="Disable random A/B order shuffling",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=42,
        help="Random seed for pair order shuffling",
    )
    parser.add_argument(
        "--point-balanced-labels",
        dest="point_balanced_labels",
        action="store_true",
        default=True,
        help="Build point-wise with balanced useful/neutral/harmful counts using min class count (default: enabled).",
    )
    parser.add_argument(
        "--no-point-balanced-labels",
        dest="point_balanced_labels",
        action="store_false",
        help="Disable point-wise label balancing.",
    )
    parser.add_argument(
        "--point-balance-seed",
        type=int,
        default=42,
        help="Random seed for point-wise balanced sampling.",
    )
    parser.add_argument(
        "--point-balance-target-count",
        type=int,
        default=None,
        help="Optional per-label sample cap for balanced point-wise (e.g. 37 -> useful/harmful/neutral each 37).",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    records = _load_records_from_input(input_path)

    dataset = args.dataset_name or _dataset_name(records, "dataset")
    dataset_lower = dataset.lower()
    pair_mode = args.pair_mode
    if pair_mode == "auto":
        pair_mode = "changed_groups_balanced" if dataset_lower in {"scienceworld", "alfworld", "babyai", "webshop"} else "label_diff"

    point_wise = build_point_wise(
        records,
        balanced_by_label=bool(args.point_balanced_labels),
        balance_seed=args.point_balance_seed,
        target_count_per_label=args.point_balance_target_count,
    )
    pair_wise, pair_balance_stats = build_pair_wise(
        records,
        pair_mode=pair_mode,
        min_reward_gap=float(args.min_reward_gap),
        shuffle_pair_order=bool(args.shuffle_pair_order),
        shuffle_seed=args.shuffle_seed,
    )

    reward_gap_stats = _group_reward_gap_stats(records) if dataset_lower == "scienceworld" else None

    point_name = f"point_wise_{dataset}_{len(point_wise)}.json"
    pair_name = f"pari_wise_{dataset}_{len(pair_wise)}.json"

    point_payload = {
        "dataset": dataset,
        "source_file": str(input_path),
        "count": len(point_wise),
        "pair_mode": pair_mode,
        "min_reward_gap": float(args.min_reward_gap),
        "shuffle_pair_order": bool(args.shuffle_pair_order),
        "shuffle_seed": args.shuffle_seed,
        "reward_gap_stats": reward_gap_stats,
        "point_balance": {
            "enabled": bool(args.point_balanced_labels),
            "seed": args.point_balance_seed,
            "target_count_per_label": args.point_balance_target_count,
        },
        "records": point_wise,
    }
    pair_payload = {
        "dataset": dataset,
        "source_file": str(input_path),
        "count": len(pair_wise),
        "pair_mode": pair_mode,
        "min_reward_gap": float(args.min_reward_gap),
        "shuffle_pair_order": bool(args.shuffle_pair_order),
        "shuffle_seed": args.shuffle_seed,
        "reward_gap_stats": reward_gap_stats,
        "pair_balance_stats": pair_balance_stats,
        "records": pair_wise,
    }

    point_path = output_dir / point_name
    pair_path = output_dir / pair_name

    _write_json(point_path, point_payload)
    _write_json(pair_path, pair_payload)

    print(f"point-wise: {point_path} (count={len(point_wise)})")
    print(f"pair-wise:  {pair_path} (count={len(pair_wise)})")
    if reward_gap_stats is not None:
        print(f"scienceworld reward-gap stats: {json.dumps(reward_gap_stats, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
