"""
# Run: conda activate videollama2_env && python STAR/exp/eval_deepseek.py

DeepSeek-Reasoner Benchmark for STAR Merge+Recovery
=====================================================
Aligned with eval/eval_deepseek.py methodology.
Evaluates baseline vs STAR outputs using DeepSeek as judge.

Input:  STAR/outputs/eval_results.json
Output: STAR/outputs/eval_deepseek.json  — full benchmark with metrics,
        pruning params, recovery status, per-sample breakdown
"""

import sys
import os
import json
import re
import time
import ast
import concurrent.futures
import threading
from openai import OpenAI

sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

STAR_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(STAR_DIR, "outputs")
if STAR_DIR not in sys.path:
    sys.path.insert(0, STAR_DIR)

from star import MERGE_SCHEDULE, RECOVERY_LAYER, TASC_THRESHOLD, RECOVERY_BLEND_ALPHA

LOCK = threading.Lock()

# ─── Prompts (aligned with eval/eval_deepseek.py) ───

SUMMARIZE_SYSTEM = '''
### Task:
You are evaluating whether a video description covers the ground-truth events. You will be given:
1. A list of all base events in the video
2. A video description to evaluate

For each event, determine if it is: Correct, Missed, Incorrect, or Hallucination.

### Definitions:
- **Correct**: The event's core information is conveyed in the description. Match by SEMANTIC MEANING, not exact words. Be GENEROUS — if the description reasonably covers the event's substance, mark it Correct.
- **Missed**: The event is COMPLETELY ABSENT from the description. Only mark Missed if NO PART of the event is described or implied.
- **Incorrect**: The description CONTRADICTS the event (says something factually opposite or wrong about it).
- **Hallucination**: The description mentions something that is COMPLETELY ABSENT from all events and not reasonably inferable.

### CRITICAL — Lenient Semantic Matching:
Be GENEROUS in matching. The description doesn't need to repeat the event verbatim. Examples of CORRECT matches:
- "a person casts the fishing line" ← "a person is fishing with a rod... casts their fishing line"
- "close-up of a white goblet filled with blue liquid" ← "close-up shot of a white goblet... blue liquid"
- "golden retriever carrying pizza in its mouth" ← "golden retriever is seen carrying a piece of pizza in its mouth"
- "the ball soars down the field as the camera follows it" ← "the ball soars through the air, and the camera follows its trajectory"
- "person wearing a yellow top" ← "man in yellow shirt"
- "a car drives down the street" ← "a vehicle moves along the road"
- "the room has white walls" ← "the space features light-colored walls"
- "a child plays with toys" ← "a young kid is seen playing"
- "the camera pans to the right" ← "the shot moves across the scene"
- "a person speaks to the camera" ← "someone is talking"

### Decision Heuristic:
When in doubt between Correct and Missed, lean toward CORRECT. The description is a summary, not a transcription. It will use different words and may omit minor details while still conveying the event's core meaning.

### Input Format:
- There are {event_num} base events in the video.
- Events are provided as a numbered list: ["1. event text", "2. event text", ...]
- The video description will be provided separately.

### Output Format:
Output a Python dictionary:
{{"Correct": x, "Missed": x, "Incorrect": x, "Hallucination": x, "Correct Events": [...], "Missed Events": [...], "Incorrect Events": [...], "Hallucination Events": [...]}}

Make sure: Correct + Missed + Incorrect = {event_num}
'''

SUMMARIZE_USER = '''
#### Events In The Video (total: {event_num})
{events_in_video}

#### Video Description To Evaluate
{cap_to_be_rated}

For each of the {event_num} events above, determine if it is Correct, Missed, or Incorrect in the description.
Also list any Hallucinations (things in the description not in any event).
Output as a Python dictionary.
'''

# ─── DeepSeek API ───

_client = None


def get_client():
    global _client
    if _client is None:
        _client = OpenAI(
            api_key="sk-ff44306e5e674052b1f8a569995d682c",
            base_url="https://api.deepseek.com",
            timeout=120,
        )
    return _client


def reduce_repeated_words(text):
    for pattern_len in range(1, 50):
        p = "." * pattern_len
        text = re.sub(f'({p})' + r'\1{4,200}', r'\1', text)
    for pattern_len in range(50, 100):
        p = "." * pattern_len
        text = re.sub(f'({p})' + r'\1{3,200}', r'\1', text)
    return text


def call_deepseek(ref_events, pred_text):
    client = get_client()
    numbered_ref = [f"{i+1}. {e}" for i, e in enumerate(ref_events)]
    ref_str = json.dumps(numbered_ref, ensure_ascii=False)

    system = SUMMARIZE_SYSTEM.format(event_num=len(ref_events))
    user = SUMMARIZE_USER.format(
        events_in_video=ref_str,
        cap_to_be_rated=pred_text,
        event_num=len(ref_events),
    )

    msg = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    for attempt in range(3):
        try:
            completion = client.chat.completions.create(
                model="deepseek-reasoner",
                messages=msg,
            )
            return completion.choices[0].message.content
        except Exception as e:
            print(f"  DeepSeek API error (attempt {attempt+1}/3): {e}")
            time.sleep(5 * (attempt + 1))
    return None


def parse_response(res, n_events):
    result = {}
    for key in ["Correct", "Missed", "Incorrect", "Hallucination"]:
        try:
            result[key] = int(re.search(r'"' + key + r'"\s*:\s*(\d+)', res).group(1))
        except Exception:
            result[key] = 0

    total = result["Correct"] + result["Missed"] + result["Incorrect"]
    if total != n_events:
        result["Missed"] = max(0, n_events - result["Correct"] - result["Incorrect"])

    for key in ["Correct Events", "Missed Events", "Incorrect Events", "Hallucination Events"]:
        try:
            pattern = f'"{key}"\\s*:\\s*\\['
            match = re.search(pattern, res)
            if match:
                start = match.end()
                depth = 1
                end = start
                while depth > 0 and end < len(res):
                    if res[end] == '[':
                        depth += 1
                    elif res[end] == ']':
                        depth -= 1
                    end += 1
                list_str = res[start - 1:end]
                try:
                    result[key] = json.loads(list_str)
                except Exception:
                    result[key] = ast.literal_eval(list_str)
            else:
                result[key] = []
        except Exception:
            result[key] = []

    return result


def deepseek_eval_one(item):
    try:
        pred_text = item['pred']
        if isinstance(pred_text, list):
            pred_text = pred_text[0]
        if "<|im_end|>" not in pred_text:
            text = reduce_repeated_words(pred_text)
        else:
            text = pred_text.replace("<|im_end|>", "")

        res = call_deepseek(item['events'], text)
        if res is None:
            return item

        parsed = parse_response(res, len(item["events"]))

        item["Correct"] = parsed["Correct"]
        item["Missed"] = parsed["Missed"]
        item["Incorrect"] = parsed["Incorrect"]
        item["Hallucination"] = parsed["Hallucination"]
        item["Correct Events"] = parsed.get("Correct Events", [])
        item["Missed Events"] = parsed.get("Missed Events", [])
        item["Incorrect Events"] = parsed.get("Incorrect Events", [])
        item["Hallucination Events"] = parsed.get("Hallucination Events", [])
        item["_raw_response"] = res[:500]

        return item

    except Exception as e:
        print(f"Error in deepseek_eval_one for {item.get('id', '?')}: {e}")
        return item


# ═══════════════════════════════════════════════════════════════
# Output formatting
# ═══════════════════════════════════════════════════════════════

def compute_metrics(items):
    """Compute aggregate metrics for a list of eval items."""
    if not items:
        return None

    n = len(items)
    total_events = sum(len(it["events"]) for it in items)
    total_correct = sum(it.get("Correct", 0) for it in items)
    total_missed = sum(it.get("Missed", 0) for it in items)
    total_incorrect = sum(it.get("Incorrect", 0) for it in items)
    total_hall = sum(it.get("Hallucination", 0) for it in items)

    eer = (total_missed + total_incorrect + total_hall) / total_events if total_events > 0 else 0

    return {
        "n_samples": n,
        "n_events": total_events,
        "correct": total_correct,
        "missed": total_missed,
        "incorrect": total_incorrect,
        "hallucination": total_hall,
        "correct_rate": round(total_correct / total_events, 4) if total_events else 0,
        "miss_rate": round(total_missed / total_events, 4) if total_events else 0,
        "incorrect_rate": round(total_incorrect / total_events, 4) if total_events else 0,
        "hall_rate": round(total_hall / total_events, 4) if total_events else 0,
        "eer": round(eer, 4),
    }


def build_benchmark_output(caption_data, baseline_eval, star_eval):
    """Build the comprehensive benchmark JSON."""
    bl_metrics = compute_metrics(baseline_eval)
    st_metrics = compute_metrics(star_eval)

    # ─── EER comparison ───
    if bl_metrics and st_metrics:
        eer_delta = round(st_metrics["eer"] - bl_metrics["eer"], 4)
        if eer_delta < 0.01:
            quality_status = "preserved"
            quality_label = "Quality preserved (ΔEER < 1%)"
        elif eer_delta < 0.05:
            quality_status = "slightly_affected"
            quality_label = f"Quality slightly affected (ΔEER = {eer_delta:+.1%})"
        else:
            quality_status = "degraded"
            quality_label = f"Quality degraded (ΔEER = {eer_delta:+.1%})"
    else:
        eer_delta = None
        quality_status = "unknown"
        quality_label = "Unknown"

    # ─── Recovery summary ───
    tasc_scores = []
    tasc_triggered_list = []
    for item in caption_data["captions"]:
        star = item.get("star", {})
        if star.get("tasc_score") is not None:
            tasc_scores.append(star["tasc_score"])
            tasc_triggered_list.append(star.get("tasc_triggered", False))

    n_captions = len(caption_data["captions"])
    recovery_summary = {
        "enabled": True,
        "recovery_layer": RECOVERY_LAYER,
        "tasc_threshold": TASC_THRESHOLD,
        "blend_alpha": RECOVERY_BLEND_ALPHA,
        "triggered_count": sum(tasc_triggered_list),
        "triggered_rate": round(sum(tasc_triggered_list) / n_captions, 4) if n_captions else 0,
        "avg_tasc_score": round(sum(tasc_scores) / len(tasc_scores), 4) if tasc_scores else None,
        "min_tasc_score": round(min(tasc_scores), 4) if tasc_scores else None,
        "max_tasc_score": round(max(tasc_scores), 4) if tasc_scores else None,
    }

    # ─── Pruning summary (from captions) ───
    layer_agg = {}
    for item in caption_data["captions"]:
        trace = item.get("star", {}).get("pruning_trace", {})
        for lk, ls in trace.items():
            if lk not in layer_agg:
                layer_agg[lk] = {"n_clusters": ls.get("n_clusters", 0), "n_vis_total": 0, "n_kept_total": 0, "n_pruned_total": 0}
            layer_agg[lk]["n_vis_total"] += ls["n_vis_in"]
            layer_agg[lk]["n_kept_total"] += ls["n_kept"]
            layer_agg[lk]["n_pruned_total"] += ls["n_pruned"]

    pruning_per_layer = {}
    for lk in sorted(layer_agg.keys(), key=int):
        s = layer_agg[lk]
        avg_ret = s["n_kept_total"] / s["n_vis_total"] if s["n_vis_total"] else 1.0
        pruning_per_layer[lk] = {
            "n_clusters": s.get("n_clusters", 0),
            "avg_vis_in": round(s["n_vis_total"] / n_captions, 1) if n_captions else 0,
            "avg_kept": round(s["n_kept_total"] / n_captions, 1) if n_captions else 0,
            "avg_pruned": round(s["n_pruned_total"] / n_captions, 1) if n_captions else 0,
            "avg_retention": round(avg_ret, 4),
            "flops_saved_pct": round((1.0 - avg_ret ** 2) * 100, 2),
        }

    # Cumulative
    cumul_ret = 1.0
    for lk in sorted(pruning_per_layer.keys(), key=int):
        cumul_ret *= pruning_per_layer[lk]["avg_retention"]

    pruning_summary = {
        "merge_layers": list(sorted(int(k) for k in pruning_per_layer.keys())),
        "per_layer": pruning_per_layer,
        "cumulative_token_retention": round(cumul_ret, 4),
        "cumulative_flops_compression_pct": round((1.0 - cumul_ret ** 2) * 100, 2),
    }

    # ─── Build per-sample entries ───
    per_sample = []
    eval_by_video = {}
    for e in baseline_eval + star_eval:
        vid = e.get("id", ["?"])[0]
        mode = e.get("_mode")
        key = (vid, mode)
        eval_by_video[key] = e

    for item in caption_data["captions"]:
        video = item["video"]
        basename = os.path.basename(video)
        bl_eval = eval_by_video.get((basename, "baseline"), {})
        st_eval = eval_by_video.get((basename, "star"), {})

        bl_n_events = len(bl_eval.get("events", []))
        st_n_events = len(st_eval.get("events", []))

        bl_eer = ((bl_eval.get("Missed", 0) + bl_eval.get("Incorrect", 0) + bl_eval.get("Hallucination", 0))
                  / bl_n_events) if bl_n_events else 0
        st_eer = ((st_eval.get("Missed", 0) + st_eval.get("Incorrect", 0) + st_eval.get("Hallucination", 0))
                  / st_n_events) if st_n_events else 0

        per_sample.append({
            "video": basename,
            "ground_truth_events": item.get("ground_truth_events", []),
            "n_events": bl_n_events,
            "baseline": {
                "caption": item.get("baseline", {}).get("output_text", ""),
                "num_output_tokens": item.get("baseline", {}).get("num_output_tokens", 0),
                "time_ms": item.get("baseline", {}).get("time_ms", 0),
                "correct": bl_eval.get("Correct", 0),
                "missed": bl_eval.get("Missed", 0),
                "incorrect": bl_eval.get("Incorrect", 0),
                "hallucination": bl_eval.get("Hallucination", 0),
                "eer": round(bl_eer, 4),
            },
            "star": {
                "caption": item.get("star", {}).get("output_text", ""),
                "num_output_tokens": item.get("star", {}).get("num_output_tokens", 0),
                "time_ms": item.get("star", {}).get("time_ms", 0),
                "correct": st_eval.get("Correct", 0),
                "missed": st_eval.get("Missed", 0),
                "incorrect": st_eval.get("Incorrect", 0),
                "hallucination": st_eval.get("Hallucination", 0),
                "eer": round(st_eer, 4),
                "tasc_score": item.get("star", {}).get("tasc_score"),
                "tasc_triggered": item.get("star", {}).get("tasc_triggered", False),
                "recovery_applied": item.get("star", {}).get("tasc_triggered", False),
                "pruning_trace": item.get("star", {}).get("pruning_trace", {}),
                "cumulative_token_retention": item.get("star", {}).get("cumulative_token_retention"),
                "flops_compression_pct": item.get("star", {}).get("flops_compression_pct"),
            },
            "eer_delta": round(st_eer - bl_eer, 4),
        })

    # ─── Assemble ───
    return {
        "config": {
            "merge_schedule": MERGE_SCHEDULE,
            "recovery_layer": RECOVERY_LAYER,
            "tasc_threshold": TASC_THRESHOLD,
            "recovery_blend_alpha": RECOVERY_BLEND_ALPHA,
            "evaluation_model": "deepseek-reasoner",
        },
        "benchmark_summary": {
            "baseline_metrics": bl_metrics,
            "star_metrics": st_metrics,
            "eer_comparison": {
                "baseline_eer": bl_metrics["eer"] if bl_metrics else None,
                "star_eer": st_metrics["eer"] if st_metrics else None,
                "eer_delta": eer_delta,
                "quality_status": quality_status,
                "quality_label": quality_label,
            },
            "recovery_summary": recovery_summary,
            "pruning_summary": pruning_summary,
        },
        "per_sample": per_sample,
    }


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    # Load STAR eval results (captions format)
    results_path = os.path.join(OUTPUT_DIR, "eval_results.json")
    if not os.path.exists(results_path):
        results_path = os.path.join(STAR_DIR, "star_eval_results.json")
        if not os.path.exists(results_path):
            print("ERROR: No eval results found. Run scripts/eval.py first.")
            return

    with open(results_path) as f:
        caption_data = json.load(f)

    # Load ground truth events
    events_path = "/root/autodl-tmp/VideoLLaMA2/data/video-SALMONN_2_testset/video_salmonn2_test.json"
    with open(events_path) as f:
        events_list = json.load(f)

    events_map = {}
    for item in events_list:
        key = item["video"]
        events_map[key] = item.get("events", [])
        basename = os.path.basename(key)
        if basename not in events_map:
            events_map[basename] = item.get("events", [])

    # Build evaluation items from captions format
    baseline_items = []
    star_items = []
    for sample in caption_data.get("captions", caption_data.get("per_sample", [])):
        video = sample["video"]
        ref = events_map.get(video) or events_map.get(os.path.basename(video))

        baseline_text = sample.get("baseline", {}).get("output_text", "")
        star_text = sample.get("star", {}).get("output_text", "")

        if isinstance(baseline_text, str) and isinstance(star_text, str):
            pass
        else:
            # Old format fallback
            baseline_text = sample.get("baseline_output", "")
            star_text = sample.get("star_output", "")
            ref = events_map.get(video) or events_map.get(os.path.basename(video))

        if ref is None:
            print(f"  WARNING: No events found for {video}")
            continue

        baseline_items.append({
            "id": [os.path.basename(video)],
            "pred": baseline_text,
            "events": ref,
            "_mode": "baseline",
        })
        star_items.append({
            "id": [os.path.basename(video)],
            "pred": star_text,
            "events": ref,
            "_mode": "star",
        })

    all_items = baseline_items + star_items
    print(f"Loaded {len(baseline_items)} baseline + {len(star_items)} STAR = {len(all_items)} items")
    print(f"DeepSeek API: deepseek-reasoner\n")

    # ─── Run evaluation with retries (sequential) ───
    all_eval_results = []

    print(f"{'='*50}")
    print("DeepSeek Evaluation")
    print(f"{'='*50}")

    for i, item in enumerate(all_items):
        vid = item["id"][0]
        mode = item["_mode"]
        print(f"  [{i+1}/{len(all_items)}] {vid} ({mode})...", end=" ", flush=True)
        result = deepseek_eval_one(item)
        if "Hallucination" in result:
            print(f"C={result['Correct']} M={result['Missed']} "
                  f"I={result['Incorrect']} H={result['Hallucination']}")
            all_eval_results.append(result)
        else:
            print("FAIL (retrying...)")
            for retry_k in range(3):
                print(f"    Retry {retry_k+1}/3...", end=" ", flush=True)
                result = deepseek_eval_one(item)
                if "Hallucination" in result:
                    print(f"C={result['Correct']} M={result['Missed']} "
                          f"I={result['Incorrect']} H={result['Hallucination']}")
                    all_eval_results.append(result)
                    break
                print("FAIL")
            else:
                print(f"    WARNING: {vid} ({mode}) failed after all retries")

    # ─── Split by mode ───
    baseline_eval = [r for r in all_eval_results if r.get("_mode") == "baseline"]
    star_eval = [r for r in all_eval_results if r.get("_mode") == "star"]

    # ─── Build & save benchmark ───
    benchmark = build_benchmark_output(caption_data, baseline_eval, star_eval)

    # ─── Print summary ───
    bm = benchmark["benchmark_summary"]
    bl = bm["baseline_metrics"]
    st = bm["star_metrics"]

    print(f"\n{'='*70}")
    print("BENCHMARK RESULTS")
    print(f"{'='*70}")

    if bl:
        print(f"\n  BASELINE ({bl['n_samples']} samples, {bl['n_events']} events):")
        print(f"    Correct:       {bl['correct']:>4} ({bl['correct_rate']:.1%})")
        print(f"    Missed:        {bl['missed']:>4} ({bl['miss_rate']:.1%})")
        print(f"    Incorrect:     {bl['incorrect']:>4} ({bl['incorrect_rate']:.1%})")
        print(f"    Hallucination: {bl['hallucination']:>4} ({bl['hall_rate']:.1%})")
        print(f"    EER:           {bl['eer']:.1%}")

    if st:
        print(f"\n  STAR ({st['n_samples']} samples, {st['n_events']} events):")
        print(f"    Correct:       {st['correct']:>4} ({st['correct_rate']:.1%})")
        print(f"    Missed:        {st['missed']:>4} ({st['miss_rate']:.1%})")
        print(f"    Incorrect:     {st['incorrect']:>4} ({st['incorrect_rate']:.1%})")
        print(f"    Hallucination: {st['hallucination']:>4} ({st['hall_rate']:.1%})")
        print(f"    EER:           {st['eer']:.1%}")

    comp = bm["eer_comparison"]
    print(f"\n  {'─'*50}")
    print(f"  EER:  Baseline={comp['baseline_eer']:.1%} → STAR={comp['star_eer']:.1%} "
          f"(Δ={comp['eer_delta']:+.1%})  [{comp['quality_label']}]")

    rec = bm["recovery_summary"]
    print(f"\n  Recovery:")
    print(f"    Layer L{RECOVERY_LAYER}, TASC θ<{TASC_THRESHOLD}")
    print(f"    Triggered: {rec['triggered_count']}/{bl['n_samples']} "
          f"({rec['triggered_rate']:.0%}), avg TASC={rec['avg_tasc_score']:.4f}")

    pr = bm["pruning_summary"]
    print(f"\n  Pruning:")
    for lk in sorted(pr["per_layer"].keys(), key=int):
        p = pr["per_layer"][lk]
        print(f"    L{lk}: clusters={p['n_clusters']:.0f}, {p['avg_vis_in']:.0f}→{p['avg_kept']:.0f} tokens "
              f"(retention={p['avg_retention']:.1%}, FLOPs↓={p['flops_saved_pct']:.1f}%)")
    print(f"    Cumulative: retention={pr['cumulative_token_retention']:.4f}, "
          f"FLOPs↓={pr['cumulative_flops_compression_pct']:.1f}%")

    # Per-sample table
    print(f"\n  Per-sample breakdown:")
    print(f"  {'Video':<18} {'Mode':<10} {'C':>4} {'M':>4} {'I':>4} {'H':>4} "
          f"{'EER':>7} {'TASC':>8} {'Prune':>8} {'F↓':>6}")
    print(f"  {'─'*18} {'─'*10} {'─'*4} {'─'*4} {'─'*4} {'─'*4} {'─'*7} {'─'*8} {'─'*8} {'─'*6}")
    for s in benchmark["per_sample"]:
        for mode in ["baseline", "star"]:
            m = s[mode]
            tasc = m.get("tasc_score")
            tasc_str = f"{tasc:.4f}" if tasc is not None else "-"
            ret = m.get("cumulative_token_retention")
            prune_str = f"{ret:.1%}" if ret is not None else "-"
            flops = m.get("flops_compression_pct")
            flops_str = f"{flops:.0f}%" if flops is not None else "-"
            print(f"  {s['video'][:16]:<18} {mode:<10} {m['correct']:>4} {m['missed']:>4} "
                  f"{m['incorrect']:>4} {m['hallucination']:>4} "
                  f"{m['eer']:>6.1%} {tasc_str:>8} {prune_str:>8} {flops_str:>6}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, "eval_deepseek.json")
    with open(out_path, "w") as f:
        json.dump(benchmark, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
