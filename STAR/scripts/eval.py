"""
# Run: conda activate videollama2_env && python STAR/scripts/eval.py --n-samples 5
# Run: conda activate videollama2_env && python STAR/scripts/eval.py --n-samples 30

STAR Merge+Recovery — N-Sample Evaluation
==========================================
Compares baseline (no merge) vs STAR (merge L5/L18/L26 + recovery at L7).
Outputs: STAR/outputs/eval_results.json, STAR/outputs/eval.log
"""

import os
import sys
import json
import re
import time
import argparse

import torch

# Ensure STAR/ is on sys.path for star/ package imports
STAR_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if STAR_DIR not in sys.path:
    sys.path.insert(0, STAR_DIR)

from star import (
    load_model_and_data, prepare_input,
    apply_star_patches, remove_star_patches,
    get_star_state, setup_logging,
    MERGE_SCHEDULE, RECOVERY_LAYER, TASC_THRESHOLD, RECOVERY_BLEND_ALPHA,
    VIDEO_TOKEN_ID,
)

DATA_DIR = "/root/autodl-tmp/VideoLLaMA2/data/video-SALMONN_2_testset"
OUTPUT_DIR = os.path.join(STAR_DIR, "outputs")


@torch.no_grad()
def run_inference(model, tokenizer, dataset, sample, sample_idx, log, mode="baseline"):
    """Run inference on one sample.

    Args:
        mode: "baseline" or "star"
    Returns:
        dict with {output_text, num_visual_tokens, time_ms, tasc_score, ...}
    """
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

    # Count visual tokens
    if input_ids_tensor is not None:
        n_vis = (input_ids_tensor == VIDEO_TOKEN_ID).sum().item()
    else:
        n_vis = 0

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
            outputs = model.generate(
                **inputs_gpu,
                max_new_tokens=1024,
                do_sample=False,
            )
    except Exception as e:
        log.error(f"[{sample_idx}] Generation failed: {e}")
        import traceback
        traceback.print_exc()
        torch.cuda.empty_cache()
        return None

    t_elapsed = (time.time() - t_start) * 1000  # ms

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
        "num_output_tokens": len(output_trimmed),
        "time_ms": t_elapsed,
        "output_text": output_text,
    }

    if mode == "star":
        state = get_star_state()
        result["tasc_score"] = state.tasc_score
        result["tasc_triggered"] = state.tasc_triggered
        result["merge_stats"] = dict(state.merge_stats)
        state.reset()
        torch.cuda.empty_cache()

    return result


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
    log.info(f"Recovery layer: L{RECOVERY_LAYER} (TASC threshold={TASC_THRESHOLD})")
    log.info(f"Recovery blend α: {RECOVERY_BLEND_ALPHA}")
    log.info(f"")

    # Load model + data
    model, tokenizer, dataset, test_data = load_model_and_data(n_samples=args.n_samples)
    test_data = test_data[:args.n_samples]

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
            log.info(f"    Time: {result['time_ms']:.0f}ms")
            log.info(f"    Output tokens: {result['num_output_tokens']}")
            preview = result['output_text'][:200].replace('\n', '\\n')
            log.info(f"    Output: {preview}...")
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
            log.info(f"    Time: {result['time_ms']:.0f}ms")
            log.info(f"    Output tokens: {result['num_output_tokens']}")
            if result.get('tasc_score') is not None:
                triggered = "⚠️ RECOVERED" if result['tasc_triggered'] else "OK"
                log.info(f"    TASC score: {result['tasc_score']:.4f} → {triggered}")
            preview = result['output_text'][:200].replace('\n', '\\n')
            log.info(f"    Output: {preview}...")

    remove_star_patches(model)

    # ─── Phase 3: Analysis ───
    log.info(f"\n{'='*60}")
    log.info(f"ANALYSIS")
    log.info(f"{'='*60}")

    n = min(len(baseline_results), len(star_results))

    log.info(f"\n  Per-sample comparison:")
    header = (f"  {'Sample':<8} {'Video':<30} {'Baseline tok':>14} {'STAR tok':>14} "
              f"{'Δ tok':>8} {'Δ time':>10} {'TASC':>8}")
    log.info(header)
    log.info(f"  {'─'*8} {'─'*30} {'─'*14} {'─'*14} {'─'*8} {'─'*10} {'─'*8}")

    for i in range(n):
        bl = baseline_results[i]
        st = star_results[i]
        delta_tok = st['num_output_tokens'] - bl['num_output_tokens']
        delta_time = st['time_ms'] - bl['time_ms']
        tasc = st.get('tasc_score', float('nan'))
        vname = bl['video'][:28]
        log.info(f"  {i:<8} {vname:<30} {bl['num_output_tokens']:>14} "
                 f"{st['num_output_tokens']:>14} {delta_tok:>+8} "
                 f"{delta_time:>+9.0f}ms {tasc:>7.4f}")

    # Summary
    avg_baseline_tok = sum(r['num_output_tokens'] for r in baseline_results[:n]) / n
    avg_star_tok = sum(r['num_output_tokens'] for r in star_results[:n]) / n
    avg_baseline_time = sum(r['time_ms'] for r in baseline_results[:n]) / n
    avg_star_time = sum(r['time_ms'] for r in star_results[:n]) / n

    tasc_scores = [r['tasc_score'] for r in star_results[:n] if r.get('tasc_score') is not None]
    tasc_triggered_count = sum(1 for r in star_results[:n] if r.get('tasc_triggered'))

    log.info(f"\n  Summary (n={n}):")
    log.info(f"    Avg output tokens: baseline={avg_baseline_tok:.1f}, "
             f"STAR={avg_star_tok:.1f} (Δ={avg_star_tok - avg_baseline_tok:+.1f})")
    log.info(f"    Avg time: baseline={avg_baseline_time:.0f}ms, "
             f"STAR={avg_star_time:.0f}ms (Δ={avg_star_time - avg_baseline_time:+.0f}ms)")

    if tasc_scores:
        log.info(f"    TASC scores: mean={sum(tasc_scores)/len(tasc_scores):.4f}, "
                 f"min={min(tasc_scores):.4f}, max={max(tasc_scores):.4f}")
        log.info(f"    TASC triggered: {tasc_triggered_count}/{n} samples")

    # ─── Compression & Retention Metrics ───
    log.info(f"\n  Compression & Retention (REAL token deletion):")
    log.info(f"  {'Layer':<8} {'θ':>6} {'Vis In':>8} {'Pruned':>8} {'Kept':>8} "
             f"{'Retention':>10} {'Seq Len Δ':>10} {'FLOPs Saved':>11}")
    log.info(f"  {'─'*8} {'─'*6} {'─'*8} {'─'*8} {'─'*8} "
             f"{'─'*10} {'─'*10} {'─'*11}")

    agg_stats = {}
    for r in star_results[:n]:
        for layer_idx, stats in r.get("merge_stats", {}).items():
            if layer_idx not in agg_stats:
                agg_stats[layer_idx] = {"n_vis": 0, "n_kept": 0, "n_pruned": 0,
                                        "theta": stats["theta"]}
            agg_stats[layer_idx]["n_vis"] += stats["n_vis"]
            agg_stats[layer_idx]["n_kept"] += stats["n_kept"]
            agg_stats[layer_idx]["n_pruned"] += stats["n_pruned"]

    cumul_ret = 1.0
    for layer_idx in sorted(agg_stats.keys()):
        s = agg_stats[layer_idx]
        ret = s["n_kept"] / s["n_vis"] if s["n_vis"] > 0 else 1.0
        cumul_ret *= ret
        flops_saved = (1.0 - ret ** 2) * 100
        log.info(f"  L{layer_idx:<7} {s['theta']:>6.2f} {s['n_vis']:>8} "
                 f"{s['n_pruned']:>8} {s['n_kept']:>8} "
                 f"{ret:>9.1%} {'-':>10} "
                 f"{flops_saved:>10.1f}%")

    if agg_stats:
        first_n_vis = agg_stats[min(agg_stats.keys())]["n_vis"]
        final_n_vis = agg_stats[max(agg_stats.keys())]["n_kept"]
        cumul_retention = cumul_ret
        cumul_flops_saved = (1.0 - cumul_retention ** 2) * 100
        log.info(f"  {'─'*8} {'─'*6} {'─'*8} {'─'*8} {'─'*8} "
                 f"{'─'*10} {'─'*10} {'─'*11}")
        log.info(f"  Token retention: {first_n_vis} → {final_n_vis} visual tokens "
                 f"(cumulative {cumul_retention:.1%})")
        log.info(f"  FLOPs compression (attention): {cumul_flops_saved:.1f}%")

    # ─── Phase 4: Qualitative comparison ───
    log.info(f"\n{'─'*50}")
    log.info(f"QUALITATIVE COMPARISON")
    log.info(f"{'─'*50}")

    for i in range(n):
        bl = baseline_results[i]
        st = star_results[i]
        log.info(f"\n  === Sample {i}: {bl['video']} ===")
        log.info(f"  BASELINE: {bl['output_text'][:300]}")
        log.info(f"  STAR:     {st['output_text'][:300]}")
        if st.get('tasc_triggered'):
            log.info(f"  [TASC RECOVERED: score={st['tasc_score']:.4f}]")

    # Save results
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results_path = os.path.join(OUTPUT_DIR, "eval_results.json")
    with open(results_path, 'w') as f:
        json.dump({
            "config": {
                "merge_schedule": MERGE_SCHEDULE,
                "recovery_layer": RECOVERY_LAYER,
                "tasc_threshold": TASC_THRESHOLD,
                "recovery_blend_alpha": RECOVERY_BLEND_ALPHA,
                "n_samples": n,
            },
            "summary": {
                "avg_baseline_tokens": avg_baseline_tok,
                "avg_star_tokens": avg_star_tok,
                "avg_baseline_time_ms": avg_baseline_time,
                "avg_star_time_ms": avg_star_time,
                "tasc_scores": tasc_scores,
                "tasc_triggered_count": tasc_triggered_count,
            },
            "per_sample": [
                {
                    "video": baseline_results[i]['video'],
                    "baseline_output": baseline_results[i]['output_text'],
                    "star_output": star_results[i]['output_text'],
                    "baseline_tokens": baseline_results[i]['num_output_tokens'],
                    "star_tokens": star_results[i]['num_output_tokens'],
                    "baseline_time_ms": baseline_results[i]['time_ms'],
                    "star_time_ms": star_results[i]['time_ms'],
                    "tasc_score": star_results[i].get('tasc_score'),
                    "tasc_triggered": star_results[i].get('tasc_triggered', False),
                    "merge_stats": star_results[i].get('merge_stats', {}),
                }
                for i in range(n)
            ],
        }, f, indent=2, ensure_ascii=False)

    log.info(f"\nResults saved to: {results_path}")
    log.info("Done.")


if __name__ == "__main__":
    main()
