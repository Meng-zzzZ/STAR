"""
# Run: conda activate videollama2_env && python STAR/scripts/eval_deepseek.py

DeepSeek-Reasoner Evaluation for STAR Merge+Recovery
=====================================================
Aligned with eval/eval_deepseek.py methodology.
Evaluates baseline vs STAR outputs using DeepSeek as judge.
Computes Correct/Missed/Incorrect/Hallucination per sample.

Input:  STAR/outputs/eval_results.json
Output: STAR/outputs/eval_deepseek.json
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

LOCK = threading.Lock()

# ─── Prompts (aligned with eval/eval_deepseek.py) ───

SUMMARIZE_SYSTEM = '''
### Task:
You are evaluating whether a video description covers the ground-truth events. You will be given:
1. A list of all base events in the video
2. A video description to evaluate

For each event, determine if it is: Correct, Missed, Incorrect, or Hallucination.

### Definitions:
- **Correct**: The event's core information is conveyed in the description. Match by SEMANTIC MEANING, not exact words.
- **Missed**: The event is NOT mentioned at all in the description.
- **Incorrect**: The description CONTRADICTS the event (says something opposite or wrong about it).
- **Hallucination**: The description mentions something that is COMPLETELY ABSENT from all events.

### CRITICAL Semantic Matching Rules:
- "a person casts the fishing line" IS described by "a person is fishing with a rod... casts their fishing line"
- "close-up of a white goblet filled with blue liquid" IS described by "close-up shot of a white goblet... blue liquid"
- "golden retriever carrying pizza in its mouth" IS described by "golden retriever is seen carrying a piece of pizza in its mouth"
- "the ball soars down the field as the camera follows it" IS described by "the ball soars through the air, and the camera follows its trajectory"
- "person wearing a yellow top" IS described by "man in yellow shirt"
- "a car drives down the street" IS described by "a vehicle moves along the road"
- If the core subject + action are mentioned, it IS Correct even if wording differs.
- Only mark as Missed if NO PART of the event is described.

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


def main():
    # Load STAR eval results
    results_path = os.path.join(OUTPUT_DIR, "eval_results.json")
    if not os.path.exists(results_path):
        # Fallback to old path
        results_path = os.path.join(STAR_DIR, "star_eval_results.json")
        if not os.path.exists(results_path):
            print(f"ERROR: No eval results found. Run scripts/eval.py first.")
            return

    with open(results_path) as f:
        star_data = json.load(f)

    # Load ground truth events
    events_path = "/root/autodl-tmp/VideoLLaMA2/data/video-SALMONN_2_testset/video_salmonn2_test.json"
    with open(events_path) as f:
        events_data = json.load(f)

    events_map = {}
    for item in events_data:
        key = item["video"]
        events_map[key] = item.get("events", [])
        basename = os.path.basename(key)
        if basename not in events_map:
            events_map[basename] = item.get("events", [])

    # Build evaluation items
    baseline_items = []
    star_items = []
    for sample in star_data["per_sample"]:
        video = sample["video"]
        ref = events_map.get(video) or events_map.get(os.path.basename(video))
        if ref is None:
            print(f"  WARNING: No events found for {video}")
            continue

        baseline_items.append({
            "id": [os.path.basename(video)],
            "pred": sample["baseline_output"],
            "events": ref,
            "_mode": "baseline",
            "_tasc_score": sample.get("tasc_score"),
            "_tasc_triggered": sample.get("tasc_triggered", False),
        })
        star_items.append({
            "id": [os.path.basename(video)],
            "pred": sample["star_output"],
            "events": ref,
            "_mode": "star",
            "_tasc_score": sample.get("tasc_score"),
            "_tasc_triggered": sample.get("tasc_triggered", False),
        })

    all_items = baseline_items + star_items
    n_total = len(all_items)
    print(f"Loaded {len(baseline_items)} baseline + {len(star_items)} STAR = {n_total} items")
    print(f"DeepSeek API: deepseek-reasoner\n")

    # ─── Run evaluation with retries ───
    total_result = []

    for round_idx in range(1):
        print(f"\n{'='*50}")
        print(f"Round {round_idx+1}")
        print(f"{'='*50}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            responses = list(executor.map(deepseek_eval_one, all_items))

        result = [r for r in responses if "Hallucination" in r]
        ignore = [r for r in responses if "Hallucination" not in r]

        print(f"  Success: {len(result)}, Failed: {len(ignore)}")

        retry_k = 0
        while len(ignore) > 0 and retry_k < 3:
            retry_k += 1
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                responses = list(executor.map(deepseek_eval_one, ignore))

            new_ok = [r for r in responses if "Hallucination" in r]
            ignore = [r for r in responses if "Hallucination" not in r]
            result += new_ok

            print(f"  Retry {retry_k}: +{len(new_ok)} success, {len(ignore)} remaining")

        if len(ignore) == 0:
            break

        all_items = ignore

    # ─── Aggregate results by mode ───
    baseline_results = [r for r in result if r.get("_mode") == "baseline"]
    star_results = [r for r in result if r.get("_mode") == "star"]

    print(f"\n{'='*70}")
    print("FINAL RESULTS")
    print(f"{'='*70}")

    for name, results in [("BASELINE", baseline_results), ("STAR", star_results)]:
        if not results:
            print(f"  {name}: NO RESULTS")
            continue

        n = len(results)
        total_events = sum(len(it["events"]) for it in results)
        total_correct = sum(it.get("Correct", 0) for it in results)
        total_missed = sum(it.get("Missed", 0) for it in results)
        total_incorrect = sum(it.get("Incorrect", 0) for it in results)
        total_hall = sum(it.get("Hallucination", 0) for it in results)

        eer = (total_missed + total_incorrect + total_hall) / total_events
        cor_rate = total_correct / total_events
        miss_rate = total_missed / total_events
        inc_rate = total_incorrect / total_events
        hall_rate = total_hall / total_events

        print(f"\n  {name} ({n} samples, {total_events} events):")
        print(f"    Correct:       {total_correct:>4} ({cor_rate:.1%})")
        print(f"    Missed:        {total_missed:>4} ({miss_rate:.1%})")
        print(f"    Incorrect:     {total_incorrect:>4} ({inc_rate:.1%})")
        print(f"    Hallucination: {total_hall:>4} ({hall_rate:.1%})")
        print(f"    EER:           {eer:.1%}  (lower = better)")

    # Comparison
    if len(baseline_results) > 0 and len(star_results) > 0:
        n_bl = len(baseline_results)
        n_st = len(star_results)
        total_ev_bl = sum(len(it["events"]) for it in baseline_results)
        total_ev_st = sum(len(it["events"]) for it in star_results)

        bl_eer = (sum(it.get("Missed", 0) + it.get("Incorrect", 0) + it.get("Hallucination", 0)
                      for it in baseline_results)) / total_ev_bl
        st_eer = (sum(it.get("Missed", 0) + it.get("Incorrect", 0) + it.get("Hallucination", 0)
                      for it in star_results)) / total_ev_st
        delta = st_eer - bl_eer

        print(f"\n  {'─'*50}")
        print(f"  EER: Baseline={bl_eer:.1%} → STAR={st_eer:.1%} (Δ={delta:+.1%})")
        if delta < 0.01:
            print(f"  ✓ STAR quality preserved (EER Δ < 1%)")
        elif delta < 0.05:
            print(f"  ~ STAR quality slightly affected (EER Δ = {delta:+.1%})")
        else:
            print(f"  ⚠ STAR quality degraded (EER Δ = {delta:+.1%})")

        # Per-sample breakdown
        print(f"\n  Per-sample:")
        print(f"  {'Video':<18} {'Mode':<10} {'C':>4} {'M':>4} {'I':>4} {'H':>4} {'TASC':>8}")
        print(f"  {'─'*18} {'─'*10} {'─'*4} {'─'*4} {'─'*4} {'─'*4} {'─'*8}")
        for it in sorted(result, key=lambda x: (x.get("id", [""])[0], x.get("_mode", ""))):
            vid = it.get("id", ["?"])[0][:16]
            mode = it.get("_mode", "?")
            c = it.get("Correct", 0)
            m = it.get("Missed", 0)
            i = it.get("Incorrect", 0)
            h = it.get("Hallucination", 0)
            tasc = it.get("_tasc_score")
            tasc_str = f"{tasc:.4f}" if tasc is not None else "-"
            print(f"  {vid:<18} {mode:<10} {c:>4} {m:>4} {i:>4} {h:>4} {tasc_str:>8}")

    # Compute EER for save
    if len(baseline_results) > 0:
        total_ev_bl = sum(len(it["events"]) for it in baseline_results)
        save_bl_eer = (sum(it.get("Missed", 0) + it.get("Incorrect", 0) + it.get("Hallucination", 0)
                           for it in baseline_results)) / total_ev_bl
    else:
        save_bl_eer = None

    if len(star_results) > 0:
        total_ev_st = sum(len(it["events"]) for it in star_results)
        save_st_eer = (sum(it.get("Missed", 0) + it.get("Incorrect", 0) + it.get("Hallucination", 0)
                           for it in star_results)) / total_ev_st
    else:
        save_st_eer = None

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = {
        "config": star_data.get("config", {}),
        "baseline_metrics": {
            "correct": sum(it.get("Correct", 0) for it in baseline_results),
            "missed": sum(it.get("Missed", 0) for it in baseline_results),
            "incorrect": sum(it.get("Incorrect", 0) for it in baseline_results),
            "hallucination": sum(it.get("Hallucination", 0) for it in baseline_results),
            "eer": round(save_bl_eer, 4) if save_bl_eer is not None else None,
        },
        "star_metrics": {
            "correct": sum(it.get("Correct", 0) for it in star_results),
            "missed": sum(it.get("Missed", 0) for it in star_results),
            "incorrect": sum(it.get("Incorrect", 0) for it in star_results),
            "hallucination": sum(it.get("Hallucination", 0) for it in star_results),
            "eer": round(save_st_eer, 4) if save_st_eer is not None else None,
        },
        "per_sample": [],
    }

    for it in sorted(result, key=lambda x: (x.get("id", [""])[0], x.get("_mode", ""))):
        out["per_sample"].append({
            "video": it.get("id", ["?"])[0],
            "mode": it.get("_mode"),
            "n_events": len(it.get("events", [])),
            "tasc_score": it.get("_tasc_score"),
            "tasc_triggered": it.get("_tasc_triggered"),
            "correct": it.get("Correct", 0),
            "missed": it.get("Missed", 0),
            "incorrect": it.get("Incorrect", 0),
            "hallucination": it.get("Hallucination", 0),
        })

    out_path = os.path.join(OUTPUT_DIR, "eval_deepseek.json")
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
