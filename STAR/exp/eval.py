"""
# Run: conda activate videollama2_env && python STAR/exp/eval.py --n-samples 5
# Run: conda activate videollama2_env && python STAR/exp/eval.py --n-samples 30

STAR Merge+Recovery — N-Sample Evaluation
==========================================
Compares baseline (no merge) vs STAR (merge + recovery) on the same videos.
Outputs:
  STAR/outputs/eval_results.json  — captions + pruning stats + summary
  STAR/outputs/eval.log           — full inference log
"""

import os
import sys
import json
import time
import argparse

import torch

STAR_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if STAR_DIR not in sys.path:
    sys.path.insert(0, STAR_DIR)

from star import (
    load_model_and_data, prepare_input,
    apply_star_patches, remove_star_patches,
    get_star_state, setup_logging,
    MERGE_SCHEDULE, RECOVERY_LAYER, RECOVERY_LAYER_2, TASC_THRESHOLD, RECOVERY_BLEND_ALPHA,
    VIDEO_TOKEN_ID,
)

DATA_DIR = "/root/autodl-tmp/video-SALMONN-2/data"
OUTPUT_DIR = os.path.join(STAR_DIR, "outputs")
EVENTS_PATH = os.path.join(DATA_DIR, "video_salmonn2_test.json")


# ═══════════════════════════════════════════════════════════════
# Inference
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def run_inference(model, tokenizer, dataset, sample, sample_idx, log, mode="baseline"):
    from star.utils import reduce_repeated_words

    video_name = sample["video"]
    video_path = os.path.join(DATA_DIR, video_name)

    if not os.path.exists(video_path):
        log.warning(f"[{sample_idx}] Video not found: {video_path}")
        return None

    prompt = sample["conversations"][0]["value"].replace("<image>", "<video>")

    inputs = prepare_input(dataset, video_path, prompt, use_audio=True)
    inputs_gpu = {k: v.cuda() for k, v in inputs.items() if isinstance(v, torch.Tensor)}

    input_ids = inputs_gpu.get("input_ids", inputs_gpu.get("inputs_embeds", None))
    if input_ids is None and "inputs_embeds" in inputs_gpu:
        input_ids_tensor = inputs_gpu["inputs_embeds"]
    else:
        input_ids_tensor = input_ids

    n_vis = (input_ids_tensor == VIDEO_TOKEN_ID).sum().item() if input_ids_tensor is not None else 0

    if mode == "star":
        state = get_star_state()
        state.reset()
        if input_ids_tensor is not None and n_vis > 0:
            vis_positions = (input_ids_tensor[0] == VIDEO_TOKEN_ID).nonzero(as_tuple=True)[0]
            if len(vis_positions) > 0:
                state.vis_start = vis_positions[0].item()
                state.vis_count = len(vis_positions)

    t_start = time.time()

    try:
        with torch.no_grad():
            outputs = model.generate(**inputs_gpu, max_new_tokens=1024, do_sample=False)
    except Exception as e:
        log.error(f"[{sample_idx}] Generation failed: {e}")
        import traceback
        traceback.print_exc()
        torch.cuda.empty_cache()
        return None

    t_elapsed = (time.time() - t_start) * 1000

    prompt_len = input_ids_tensor.shape[1]
    output_trimmed = outputs[0, prompt_len:]
    output_text = tokenizer.decode(output_trimmed, skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)
    output_text = reduce_repeated_words(output_text)
    if "<|im_end|>" in output_text:
        output_text = output_text.replace("<|im_end|>", "")

    result = {
        "sample_idx": sample_idx,
        "video": video_name,
        "mode": mode,
        "num_visual_tokens": n_vis,
        "num_output_tokens": int(len(output_trimmed)),
        "time_ms": round(t_elapsed),
        "output_text": output_text,
    }

    if mode == "star":
        state = get_star_state()
        result["tasc_score"] = state.tasc_score
        result["tasc_triggered"] = state.tasc_triggered
        result["merge_stats"] = {str(k): v for k, v in state.merge_stats.items()}
        state.reset()
        torch.cuda.empty_cache()

    return result


# ═══════════════════════════════════════════════════════════════
# Output formatting
# ═══════════════════════════════════════════════════════════════

def build_captions_output(baseline_results, star_results, events_map, test_data):
    """Build the captions JSON: side-by-side baseline/STAR with pruning stats."""
    n = min(len(baseline_results), len(star_results))
    captions = []

    for i in range(n):
        bl = baseline_results[i]
        st = star_results[i]
        video = bl["video"]

        ref_events = events_map.get(video) or events_map.get(os.path.basename(video)) or []
        prompt = test_data[i]["conversations"][0]["value"].replace("<image>", "<video>")

        # Pruning trace per layer
        pruning_trace = {}
        cumul_ret = 1.0
        cumul_vis = bl["num_visual_tokens"]
        for layer_key in sorted(
            [k for k in st.get("merge_stats", {}).keys() if isinstance(k, int) or k.isdigit()],
            key=lambda k: int(k)
        ):
            s = st["merge_stats"][layer_key]
            layer_ret = s["n_kept"] / s["n_vis"] if s["n_vis"] else 1.0
            cumul_vis = s["n_kept"]
            cumul_ret *= layer_ret
            pruning_trace[layer_key] = {
                "n_vis_in": int(s["n_vis"]),
                "n_kept": int(s["n_kept"]),
                "n_pruned": int(s["n_pruned"]),
                "n_clusters": int(s.get("n_clusters", 0)),
                "retention": round(layer_ret, 4),
            }

        captions.append({
            "video": video,
            "prompt": prompt,
            "ground_truth_events": ref_events,
            "baseline": {
                "output_text": bl["output_text"],
                "num_output_tokens": bl["num_output_tokens"],
                "time_ms": bl["time_ms"],
                "num_visual_tokens": bl["num_visual_tokens"],
            },
            "star": {
                "output_text": st["output_text"],
                "num_output_tokens": st["num_output_tokens"],
                "time_ms": st["time_ms"],
                "num_visual_tokens_initial": st.get("num_visual_tokens", 0),
                "tasc_score": st.get("tasc_score"),
                "tasc_triggered": st.get("tasc_triggered", False),
                "recovery_applied": st.get("tasc_triggered", False),
                "pruning_trace": pruning_trace,
                "cumulative_token_retention": round(cumul_ret, 4),
                "flops_compression_pct": round((1.0 - cumul_ret ** 2) * 100, 2),
            },
        })

    return captions


def build_summary(baseline_results, star_results, n):
    """Build summary with compression and recovery stats."""
    avg_bl_tok = sum(r["num_output_tokens"] for r in baseline_results[:n]) / n
    avg_st_tok = sum(r["num_output_tokens"] for r in star_results[:n]) / n
    avg_bl_time = sum(r["time_ms"] for r in baseline_results[:n]) / n
    avg_st_time = sum(r["time_ms"] for r in star_results[:n]) / n

    tasc_scores = [r["tasc_score"] for r in star_results[:n] if r.get("tasc_score") is not None]
    tasc_triggered = sum(1 for r in star_results[:n] if r.get("tasc_triggered"))

    # Aggregate per-layer pruning stats
    layer_stats = {}
    for r in star_results[:n]:
        for layer_key, s in r.get("merge_stats", {}).items():
            if layer_key not in layer_stats:
                layer_stats[layer_key] = {"n_vis_total": 0, "n_kept_total": 0,
                                          "n_pruned_total": 0, "n_clusters_total": 0}
            # merge layers use n_vis/n_kept/n_pruned; recovery layers use vis_before/vis_after
            n_vis = s.get("n_vis", s.get("vis_before", 0))
            n_kept = s.get("n_kept", s.get("vis_after", 0))
            n_pruned = s.get("n_pruned", n_vis - n_kept)
            layer_stats[layer_key]["n_vis_total"] += n_vis
            layer_stats[layer_key]["n_kept_total"] += n_kept
            layer_stats[layer_key]["n_pruned_total"] += n_pruned
            layer_stats[layer_key]["n_clusters_total"] += s.get("n_clusters", s.get("n_overmerged", 0))

    per_layer = {}
    cumul_ret = 1.0
    for layer_key in sorted(
        [k for k in layer_stats.keys() if isinstance(k, int) or k.isdigit()],
        key=lambda k: int(k)
    ):
        s = layer_stats[layer_key]
        avg_ret = s["n_kept_total"] / s["n_vis_total"] if s["n_vis_total"] else 1.0
        cumul_ret *= avg_ret
        per_layer[layer_key] = {
            "avg_vis_in": round(s["n_vis_total"] / n, 1),
            "avg_kept": round(s["n_kept_total"] / n, 1),
            "avg_pruned": round(s["n_pruned_total"] / n, 1),
            "avg_clusters": round(s["n_clusters_total"] / n, 1),
            "avg_retention": round(avg_ret, 4),
            "flops_saved_pct": round((1.0 - avg_ret ** 2) * 100, 2),
        }

    cumul_flops = round((1.0 - cumul_ret ** 2) * 100, 2)

    return {
        "n_samples": n,
        "inference": {
            "avg_baseline_tokens": round(avg_bl_tok, 1),
            "avg_star_tokens": round(avg_st_tok, 1),
            "delta_tokens": round(avg_st_tok - avg_bl_tok, 1),
            "avg_baseline_time_ms": round(avg_bl_time, 1),
            "avg_star_time_ms": round(avg_st_time, 1),
            "delta_time_ms": round(avg_st_time - avg_bl_time, 1),
            "speedup_pct": round((1.0 - avg_st_time / avg_bl_time) * 100, 1) if avg_bl_time > 0 else None,
        },
        "recovery": {
            "enabled": True,
            "layer": RECOVERY_LAYER,
            "tasc_threshold": TASC_THRESHOLD,
            "blend_alpha": RECOVERY_BLEND_ALPHA,
            "triggered_count": tasc_triggered,
            "triggered_rate": round(tasc_triggered / n, 4) if n > 0 else 0,
            "avg_tasc_score": round(sum(tasc_scores) / len(tasc_scores), 4) if tasc_scores else None,
            "min_tasc_score": round(min(tasc_scores), 4) if tasc_scores else None,
            "max_tasc_score": round(max(tasc_scores), 4) if tasc_scores else None,
        },
        "compression": {
            "cumulative_token_retention": round(cumul_ret, 4),
            "cumulative_flops_compression_pct": cumul_flops,
            "per_layer": per_layer,
        },
    }


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()

    log = setup_logging(os.path.join(OUTPUT_DIR, "eval.log"))

    log.info(f"{'='*60}")
    log.info(f"STAR Merge+Recovery Evaluation — {args.n_samples} samples")
    log.info(f"{'='*60}")
    log.info(f"Merge schedule: {json.dumps(MERGE_SCHEDULE, indent=2)}")
    log.info(f"Recovery: L{RECOVERY_LAYER} (TASC θ={TASC_THRESHOLD}, α={RECOVERY_BLEND_ALPHA})")
    log.info(f"")

    # Load model + data + events
    model, tokenizer, dataset, test_data = load_model_and_data(n_samples=args.n_samples)
    test_data = test_data[:args.n_samples]

    with open(EVENTS_PATH) as f:
        events_list = json.load(f)
    events_map = {}
    for item in events_list:
        key = item["video"]
        events_map[key] = item.get("events", [])
        basename = os.path.basename(key)
        if basename not in events_map:
            events_map[basename] = item.get("events", [])

    # ─── Phase 1: Baseline ───
    log.info(f"\n{'─'*50}")
    log.info(f"Phase 1: BASELINE (no merge)")
    log.info(f"{'─'*50}")

    baseline_results = []
    for i, sample in enumerate(test_data):
        log.info(f"\n  [{i+1}/{len(test_data)}] {sample['video']}")
        result = run_inference(model, tokenizer, dataset, sample, i, log, mode="baseline")
        if result:
            baseline_results.append(result)
            log.info(f"    Visual tokens: {result['num_visual_tokens']}")
            log.info(f"    Time: {result['time_ms']:.0f}ms  Tokens: {result['num_output_tokens']}")
            log.info(f"    Output: {result['output_text'][:200].replace(chr(10), chr(92)+'n')}...")
            torch.cuda.empty_cache()

    # ─── Phase 2: STAR ───
    log.info(f"\n{'─'*50}")
    log.info(f"Phase 2: STAR (merge + recovery)")
    log.info(f"{'─'*50}")

    apply_star_patches(model)

    star_results = []
    for i, sample in enumerate(test_data):
        log.info(f"\n  [{i+1}/{len(test_data)}] {sample['video']}")
        result = run_inference(model, tokenizer, dataset, sample, i, log, mode="star")
        if result:
            star_results.append(result)
            log.info(f"    Visual tokens: {result['num_visual_tokens']}")
            log.info(f"    Time: {result['time_ms']:.0f}ms  Tokens: {result['num_output_tokens']}")
            if result.get('tasc_score') is not None:
                triggered = "⚠️ RECOVERED" if result['tasc_triggered'] else "OK"
                log.info(f"    TASC: {result['tasc_score']:.4f} → {triggered}")
            log.info(f"    Output: {result['output_text'][:200].replace(chr(10), chr(92)+'n')}...")

    remove_star_patches(model)

    # ─── Phase 3: Analysis ───
    n = min(len(baseline_results), len(star_results))
    log.info(f"\n{'='*60}")
    log.info(f"ANALYSIS ({n} paired samples)")
    log.info(f"{'='*60}")

    log.info(f"\n  {'Sample':<8} {'Video':<28} {'BL tok':>7} {'ST tok':>7} {'Δ tok':>7} {'Δ time':>8}  {'TASC':>8}")
    log.info(f"  {'─'*8} {'─'*28} {'─'*7} {'─'*7} {'─'*7} {'─'*8}  {'─'*8}")
    for i in range(n):
        bl = baseline_results[i]
        st = star_results[i]
        dt = st["num_output_tokens"] - bl["num_output_tokens"]
        dtime = st["time_ms"] - bl["time_ms"]
        tasc = st.get("tasc_score", float("nan"))
        tasc_str = f"{tasc:>7.4f}" if tasc is not None else f"{'N/A':>7}"
        log.info(f"  {i:<8} {bl['video'][:28]:<28} {bl['num_output_tokens']:>7} "
                 f"{st['num_output_tokens']:>7} {dt:>+7} {dtime:>+8.0f}ms  {tasc_str}")

    summary = build_summary(baseline_results, star_results, n)

    log.info(f"\n  Summary:")
    log.info(f"    Avg tokens: baseline={summary['inference']['avg_baseline_tokens']:.1f}, "
             f"STAR={summary['inference']['avg_star_tokens']:.1f} "
             f"(Δ={summary['inference']['delta_tokens']:+.1f})")
    log.info(f"    Avg time:   baseline={summary['inference']['avg_baseline_time_ms']:.0f}ms, "
             f"STAR={summary['inference']['avg_star_time_ms']:.0f}ms "
             f"(speedup={summary['inference']['speedup_pct']:+.1f}%)")
    log.info(f"    TASC: triggered={summary['recovery']['triggered_count']}/{n}, "
             f"avg={summary['recovery']['avg_tasc_score']}")

    log.info(f"\n  Compression:")
    for lk, ls in summary["compression"]["per_layer"].items():
        log.info(f"    L{lk}: {ls['avg_vis_in']:.0f}→{ls['avg_kept']:.0f} "
                 f"({ls['avg_clusters']:.0f} clusters, prune {ls['avg_pruned']:.0f}), "
                 f"retention={ls['avg_retention']:.1%}, FLOPs↓={ls['flops_saved_pct']:.1f}%")
    log.info(f"    Cumulative: retention={summary['compression']['cumulative_token_retention']:.4f}, "
             f"FLOPs↓={summary['compression']['cumulative_flops_compression_pct']:.1f}%")

    # ─── Build output JSON ───
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    captions = build_captions_output(baseline_results, star_results, events_map, test_data)

    output = {
        "config": {
            "merge_schedule": MERGE_SCHEDULE,
            "recovery_layer": RECOVERY_LAYER,
            "recovery_layer_2": RECOVERY_LAYER_2,
            "tasc_threshold": TASC_THRESHOLD,
            "recovery_blend_alpha": RECOVERY_BLEND_ALPHA,
            "max_new_tokens": args.max_new_tokens,
        },
        "summary": summary,
        "captions": captions,
    }

    results_path = os.path.join(OUTPUT_DIR, "eval_results.json")
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    log.info(f"\nResults saved to: {results_path}")
    log.info("Done.")


if __name__ == "__main__":
    main()
