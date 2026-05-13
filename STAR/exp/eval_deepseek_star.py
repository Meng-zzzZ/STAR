"""
# Run: conda activate videollama2_env && python STAR/exp/eval_deepseek_star.py

DeepSeek evaluation of STAR v4.0 merge-only 5-sample results.
Evaluates both baseline and STAR captions against ground-truth events,
then prints a LaTeX conference-format table.
"""
import sys
import os
import json
import re
import time
import concurrent.futures
import threading
from tqdm import tqdm
from openai import OpenAI

sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

LOCK = threading.Lock()

STAR_OUTPUT = "/root/autodl-tmp/video-SALMONN-2/STAR/outputs/eval_results.json"
EVENTS_FILE = "/root/autodl-tmp/video-SALMONN-2/data/video_salmonn2_test.json"
OUTPUT_DIR = "/root/autodl-tmp/video-SALMONN-2/STAR/outputs"

summarize_prompt_system = '''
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

summarize_prompt = '''
#### Events In The Video (total: {event_num})
{events_in_video}

#### Video Description To Evaluate
{cap_to_be_rated}

For each of the {event_num} events above, determine if it is Correct, Missed, or Incorrect in the description.
Also list any Hallucinations (things in the description not in any event).
Output as a Python dictionary.
'''

_client = None

def get_client():
    global _client
    if _client is None:
        _client = OpenAI(
            api_key="sk-ff44306e5e674052b1f8a569995d682c",
            base_url="https://api.deepseek.com",
        )
    return _client


def gpt_caption(ref, pred):
    client = get_client()
    numbered_ref = [f"{i+1}. {e}" for i, e in enumerate(ref)]
    ref_str = json.dumps(numbered_ref, ensure_ascii=False)

    temp_query_system = summarize_prompt_system.format(event_num=len(ref))
    temp_summarize_prompt = summarize_prompt.format(
        events_in_video=ref_str,
        cap_to_be_rated=pred,
        event_num=len(ref),
    )

    msg = [
        {"role": "system", "content": temp_query_system},
        {"role": "user", "content": temp_summarize_prompt}
    ]
    completion = client.chat.completions.create(
        model="deepseek-reasoner",
        messages=msg,
    )
    return completion.choices[0].message.content


def reduce_repeated_words(text):
    for i in range(1, 50):
        p = "." * i
        text = re.sub(f'({p})' + r'\1{4,200}', r'\1', text)
    for i in range(50, 100):
        p = "." * i
        text = re.sub(f'({p})' + r'\1{3,200}', r'\1', text)
    return text


def parse_response(res, n_events):
    result = {}
    try:
        result["Correct"] = int(re.search(r'"Correct"\s*:\s*(\d+)', res).group(1))
    except:
        result["Correct"] = 0
    try:
        result["Missed"] = int(re.search(r'"Missed"\s*:\s*(\d+)', res).group(1))
    except:
        result["Missed"] = 0
    try:
        result["Incorrect"] = int(re.search(r'"Incorrect"\s*:\s*(\d+)', res).group(1))
    except:
        result["Incorrect"] = 0
    try:
        result["Hallucination"] = int(re.search(r'"Hallucination"\s*:\s*(\d+)', res).group(1))
    except:
        result["Hallucination"] = 0

    total = result["Correct"] + result["Missed"] + result["Incorrect"]
    if total != n_events:
        result["Missed"] = max(0, n_events - result["Correct"] - result["Incorrect"])
    return result


def gpt_extract(item):
    try:
        if "<|im_end|>" not in item['pred']:
            text = reduce_repeated_words(item["pred"])
        else:
            text = item['pred'].replace("<|im_end|>", "")

        res = gpt_caption(item['events'], text)
        parsed = parse_response(res, len(item["events"]))
        item.update(parsed)
        item["_raw_response"] = res[:500]
        return item
    except Exception as e:
        print(f"Error for {item.get('id', '?')}: {e}")
        return item


def run_eval(caption_items, output_path, label):
    """Run DeepSeek eval on a list of {id, events, pred} dicts."""
    print(f"\n{'='*60}")
    print(f"DeepSeek Evaluation: {label}")
    print(f"{'='*60}")

    res_data = caption_items[:]
    result = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        responses = list(tqdm(executor.map(gpt_extract, res_data), total=len(res_data)))

    ok = [r for r in responses if "Hallucination" in r]
    ignore = [r for r in responses if "Hallucination" not in r]
    result = ok

    print(f"Round 1: {len(ok)} success, {len(ignore)} failed")

    retry_k = 0
    while len(ignore) > 0 and retry_k < 3:
        retry_k += 1
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            responses = list(tqdm(executor.map(gpt_extract, ignore), total=len(ignore)))
        new_ok = [r for r in responses if "Hallucination" in r]
        ignore = [r for r in responses if "Hallucination" not in r]
        result += new_ok
        print(f"  Retry {retry_k}: +{len(new_ok)} success, {len(ignore)} remaining")

    with open(output_path, 'w') as fp:
        json.dump(result, fp, indent=2, ensure_ascii=False)

    if len(result) == 0:
        print("ERROR: No valid results!")
        return None

    total_events = sum(len(it["events"]) for it in result)
    total_correct = sum(it.get("Correct", 0) for it in result)
    total_missed = sum(it.get("Missed", 0) for it in result)
    total_incorrect = sum(it.get("Incorrect", 0) for it in result)
    total_hall = sum(it.get("Hallucination", 0) for it in result)

    metrics = {
        "label": label,
        "n_samples": len(result),
        "n_events": total_events,
        "correct": total_correct,
        "missed": total_missed,
        "incorrect": total_incorrect,
        "hallucination": total_hall,
        "correct_rate": round(total_correct / total_events, 4),
        "miss_rate": round(total_missed / total_events, 4),
        "incorrect_rate": round(total_incorrect / total_events, 4),
        "hall_rate": round(total_hall / total_events, 4),
        "eer": round((total_missed + total_incorrect + total_hall) / total_events, 4),
    }

    print(f"\n--- {label} Results ---")
    print(f"Samples: {len(result)}, Events: {total_events}")
    print(f"Correct: {total_correct} ({metrics['correct_rate']:.1%})")
    print(f"Missed: {total_missed} ({metrics['miss_rate']:.1%})")
    print(f"Incorrect: {total_incorrect} ({metrics['incorrect_rate']:.1%})")
    print(f"Hallucination: {total_hall} ({metrics['hall_rate']:.1%})")
    print(f"EER: {metrics['eer']:.1%}")

    return metrics


def make_latex_table(baseline_metrics, star_metrics, star_summary):
    """Generate LaTeX conference-format table."""
    comp = star_summary["compression"]
    inf = star_summary["inference"]

    flops = comp["cumulative_flops_compression_pct"]
    retention = comp["cumulative_token_retention"]

    b = baseline_metrics
    s = star_metrics

    table = r"""\begin{table}[t]
\centering
\caption{STAR v4.0 (merge-only) vs.\ Baseline on video-SALMONN-2 (5 samples).}
\label{tab:star_v4_merge}
\begin{tabular}{lcccc}
\toprule
& \textbf{Baseline} & \textbf{STAR v4.0} & \textbf{$\Delta$} & \textbf{Rel.} \\
\midrule"""
    table += f"""
\\textbf{{Correct}}       & {b['correct']} & {s['correct']} & {s['correct'] - b['correct']:+d} & — \\\\
\\textbf{{Missed}}        & {b['missed']} & {s['missed']} & {s['missed'] - b['missed']:+d} & — \\\\
\\textbf{{Incorrect}}     & {b['incorrect']} & {s['incorrect']} & {s['incorrect'] - b['incorrect']:+d} & — \\\\
\\textbf{{Hallucination}} & {b['hallucination']} & {s['hallucination']} & {s['hallucination'] - b['hallucination']:+d} & — \\\\
\midrule
\\textbf{{EER}}           & {b['eer']:.1%} & {s['eer']:.1%} & {s['eer'] - b['eer']:+.1%} & \\textbf{{{'+' if s['eer'] < b['eer'] else ''}{s['eer']/b['eer'] - 1:.1%}}} \\\\
\midrule
\\textbf{{Token Retention}} & 100\\% & {retention:.1%} & — & — \\\\
\\textbf{{FLOPs Compress.}} & 0\\% & \\textbf{{{flops:.1f}\\%}} & — & — \\\\
\\textbf{{Wall-clock}}    & {inf['avg_baseline_time_ms']:.0f}ms & {inf['avg_star_time_ms']:.0f}ms & {inf['delta_time_ms']:+.0f}ms & \\textbf{{{inf['speedup_pct']:+.1f}\\%}} \\\\
\\textbf{{Output Tokens}} & {inf['avg_baseline_tokens']:.1f} & {inf['avg_star_tokens']:.1f} & {inf['delta_tokens']:+.1f} & {inf['delta_tokens']/inf['avg_baseline_tokens']:+.1%} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}"""

    # Per-layer breakdown
    per_layer = r"""\begin{table}[t]
\centering
\caption{Per-layer merge statistics (STAR v4.0, merge-only).}
\label{tab:star_v4_per_layer}
\begin{tabular}{lccccc}
\toprule
\textbf{Layer} & \textbf{Tokens In} & \textbf{Tokens Out} & \textbf{Retention} & \textbf{FLOPs Saved} & \textbf{Zone} \\
\midrule"""

    for layer_id in ["5", "12", "18", "26"]:
        pl = comp["per_layer"][layer_id]
        zone = "H1 reading" if layer_id == "5" else "H2 consolidation"
        per_layer += f"""
L{layer_id} & {pl['avg_vis_in']:.0f} & {pl['avg_kept']:.0f} & {pl['avg_retention']:.1%} & {pl['flops_saved_pct']:.1f}\\% & {zone} \\\\"""

    per_layer += r"""
\bottomrule
\end{tabular}
\end{table}"""

    return table + "\n\n" + per_layer


def main():
    # Load STAR eval results
    with open(STAR_OUTPUT) as f:
        star_data = json.load(f)

    # Load ground truth events
    with open(EVENTS_FILE) as f:
        events_data = json.load(f)

    event_map = {}
    for item in events_data:
        event_map[item["video"]] = item["events"]

    # Build eval items for baseline and STAR
    baseline_items = []
    star_items = []

    for cap in star_data["captions"]:
        vid = cap["video"]
        # Extract just the filename for matching
        basename = os.path.basename(vid)  # e.g., "0.mp4"
        vid_noslash = basename  # for matching with events_data keys

        # Try to find events
        events = None
        for key_candidate in [vid_noslash, vid]:
            if key_candidate in event_map:
                events = event_map[key_candidate]
                break

        if events is None:
            print(f"WARNING: No events found for {vid}")
            continue

        baseline_items.append({
            "id": [basename],
            "events": events,
            "pred": cap["baseline"]["output_text"],
        })
        star_items.append({
            "id": [basename],
            "events": events,
            "pred": cap["star"]["output_text"],
        })

    print(f"Prepared {len(baseline_items)} eval items")

    # Run DeepSeek on baseline
    baseline_metrics = run_eval(
        baseline_items,
        os.path.join(OUTPUT_DIR, "deepseek_baseline.json"),
        "BASELINE"
    )

    # Run DeepSeek on STAR
    star_metrics = run_eval(
        star_items,
        os.path.join(OUTPUT_DIR, "deepseek_star.json"),
        "STAR v4.0"
    )

    if baseline_metrics is None or star_metrics is None:
        print("ERROR: Evaluation failed!")
        return

    # Save combined metrics
    combined = {
        "baseline": baseline_metrics,
        "star": star_metrics,
        "star_summary": star_data["summary"],
    }
    with open(os.path.join(OUTPUT_DIR, "deepseek_combined.json"), 'w') as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)

    # Print LaTeX table
    print("\n\n" + "=" * 60)
    print("LATEX TABLE")
    print("=" * 60)
    latex = make_latex_table(baseline_metrics, star_metrics, star_data["summary"])
    print(latex)


if __name__ == "__main__":
    main()
