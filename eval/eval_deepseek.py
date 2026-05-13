"""Evaluation with DeepSeek-Reasoner (R1) for better semantic matching."""
import sys
import time
import copy
import os
import json
import concurrent.futures
import threading
from tqdm import tqdm
import ast
import random
import re
from openai import OpenAI

sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

LOCK = threading.Lock()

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

seed = 2024

_client = None

def get_client():
    global _client
    if _client is None:
        _client = OpenAI(
            api_key="sk-ff44306e5e674052b1f8a569995d682c",
            base_url="https://api.deepseek.com",
        )
    return _client


def gpt_caption(ref, pred, summarize_prompt_system=None, summarize_prompt=None):
    client = get_client()
    # Format events as numbered list for easier reference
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


res_file = "/root/autodl-tmp/video-SALMONN-2/eval/salmonn2_bench_results.json"
output_json = "/root/autodl-tmp/video-SALMONN-2/eval/salmonn2_bench_eval_deepseek_reasoner.json"

events_file = "/root/autodl-tmp/video-SALMONN-2/data/video_salmonn2_test.json"

with open(res_file, 'r') as fp:
    res_data = json.load(fp)

with open(events_file, 'r') as fp:
    events_data = json.load(fp)

map_dic = {}
for item in events_data:
    map_dic[item["video"]] = item

for item in res_data:
    vid = item['id'][0]
    match_key = vid if vid in map_dic else ("video/" + vid if "video/" + vid in map_dic else None)
    if match_key:
        events = map_dic[match_key]["events"]
        map_dic[match_key] = item
        map_dic[match_key]["events"] = events

res_data = list(map_dic.values())
# Only keep items that actually have predictions (res_data may be a subset)
res_data = [item for item in res_data if "pred" in item]
print(f"Total samples: {len(res_data)}")

def reduce_repeated_words(text):
    pattern = "."
    for i in range(1, 50):
        p = pattern * i
        text = re.sub(f'({p})' + r'\1{4,200}', r'\1', text)
    for i in range(50, 100):
        p = pattern * i
        text = re.sub(f'({p})' + r'\1{3,200}', r'\1', text)
    return text


def parse_response(res, n_events):
    """Parse the DeepSeek response into counts and event lists."""
    result = {}

    # Extract numeric counts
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

    # Validate: Correct + Missed + Incorrect should equal n_events
    total = result["Correct"] + result["Missed"] + result["Incorrect"]
    if total != n_events:
        # Try to fix: set Missed = n_events - Correct - Incorrect
        result["Missed"] = max(0, n_events - result["Correct"] - result["Incorrect"])

    # Extract event lists (store under "X Events" key to not overwrite counts)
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
                list_str = res[start-1:end]
                try:
                    result[key] = json.loads(list_str)
                except:
                    result[key] = ast.literal_eval(list_str)
            else:
                result[key] = []
        except:
            result[key] = []

    return result


def gpt_extract(item):
    try:
        if isinstance(item['pred'], list):
            item['pred'] = item['pred'][0]
        if "<|im_end|>" not in item['pred']:
            text = reduce_repeated_words(item["pred"])
        else:
            text = item['pred'].replace("<|im_end|>", "")

        res = gpt_caption(item['events'], text,
                         summarize_prompt_system=summarize_prompt_system,
                         summarize_prompt=summarize_prompt)

        parsed = parse_response(res, len(item["events"]))

        item["Correct"] = parsed["Correct"]
        item["Missed"] = parsed["Missed"]
        item["Incorrect"] = parsed["Incorrect"]
        item["Hallucination"] = parsed["Hallucination"]
        item["Correct Event"] = parsed.get("Correct Events", [])
        item["Missed Event"] = parsed.get("Missed Events", [])
        item["Incorrect Event"] = parsed.get("Incorrect Events", [])
        item["Hallucination Event"] = parsed.get("Hallucination Events", [])
        item["_raw_response"] = res[:500]

        return item

    except Exception as e:
        print(f"Error in gpt_extract for {item.get('id', '?')}: {e}")
        return item


# Run evaluation with retries
total_result = []

for i in range(1):  # 3 rounds
    print(f"\n{'='*50}")
    print(f"Round {i+1}")
    print(f"{'='*50}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        responses = list(tqdm(executor.map(gpt_extract, res_data), total=len(res_data)))

    result = [r for r in responses if "Hallucination" in r]
    ignore = [r for r in responses if "Hallucination" not in r]

    # Save intermediate results
    with open(output_json, 'w') as fp:
        json.dump(result, fp, indent=2, ensure_ascii=False)

    print(f"Success: {len(result)}, Failed: {len(ignore)}")

    # Retry failed ones
    retry_k = 0
    while len(ignore) > 0 and retry_k < 3:
        retry_k += 1
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            responses = list(tqdm(executor.map(gpt_extract, ignore), total=len(ignore)))

        new_ok = [r for r in responses if "Hallucination" in r]
        ignore = [r for r in responses if "Hallucination" not in r]
        result += new_ok

        with open(output_json, 'w') as fp:
            json.dump(result, fp, indent=2, ensure_ascii=False)
        print(f"  Retry {retry_k}: +{len(new_ok)} success, {len(ignore)} remaining")

    if len(ignore) == 0:
        break

    # Update res_data for next round
    res_data = ignore

# Final metrics
if len(result) > 0:
    total_events = sum(len(it["events"]) for it in result)
    total_missed = sum(it.get("Missed", 0) for it in result)
    total_incorrect = sum(it.get("Incorrect", 0) for it in result)
    total_hall = sum(it.get("Hallucination", 0) for it in result)
    total_correct = sum(it.get("Correct", 0) for it in result)

    eer = (total_missed + total_incorrect + total_hall) / total_events
    miss_rate = total_missed / total_events
    inc_rate = total_incorrect / total_events
    hall_rate = total_hall / total_events
    cor_rate = total_correct / total_events

    print(f"\n{'='*50}")
    print(f"FINAL METRICS ({len(result)} samples, {total_events} events)")
    print(f"{'='*50}")
    print(f"Correct:      {total_correct} ({cor_rate:.1%})")
    print(f"Missed:       {total_missed} ({miss_rate:.1%})")
    print(f"Incorrect:    {total_incorrect} ({inc_rate:.1%})")
    print(f"Hallucination:{total_hall} ({hall_rate:.1%})")
    print(f"EER:          {eer:.1%}")
    print(f"\nOfficial: Miss=10.0%, Hall=12.9%, EER=22.9%")

    metrics = {
        "n_samples": len(result),
        "n_events": total_events,
        "correct": total_correct,
        "missed": total_missed,
        "incorrect": total_incorrect,
        "hallucination": total_hall,
        "correct_rate": round(cor_rate, 4),
        "miss_rate": round(miss_rate, 4),
        "incorrect_rate": round(inc_rate, 4),
        "hall_rate": round(hall_rate, 4),
        "eer": round(eer, 4),
    }
    with open(output_json.replace(".json", "_metrics.json"), 'w') as fp:
        json.dump(metrics, fp, indent=2)
    print(f"\nMetrics saved to {output_json.replace('.json', '_metrics.json')}")
else:
    print("ERROR: No valid results!")
