# Project Guidelines

everything is working on a conda env called videollama2_env

## CRITICAL: Destructive Operations

**NEVER run `rm -rf` on directories under `/root/autodl-tmp/` without explicit per-directory confirmation from the user.** Do not batch-delete directories you assume are "reference clones" — these repos contain user-written custom code, training scripts, and downloaded datasets (hundreds of GB). Always list each directory individually and ask before deleting any of them.

## Script Launch Commands

Every Python script must have a launch command comment in its header (line 1-3). Format:

```python
"""
# Run: conda activate videollama2_env && python <relative/path/to/script.py> [--args ...]

Script description...
"""
```

This lets anyone immediately see how to run the script without reading the code.

## Eval & Inference Scripts — Logging

All eval and inference scripts must output a log file to the same directory as the script (or a user-specified `--log` path). The log should include:
- Timestamps for each sample processed
- Current progress (e.g. `[3/483]`)
- Model output text for each sample
- Any errors/warnings

This lets the user monitor progress and output quality in real time via `tail -f <logfile>`.

Pattern:
```python
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(message)s',
    datefmt='%H:%M:%S',
    handlers=[
        logging.FileHandler(log_path),
        logging.StreamHandler(sys.stdout),
    ]
)
```

## STAR Design Document

`STAR/DESIGN.md` is the canonical design document. When the approach changes, update DESIGN.md first, then implement. Read DESIGN.md before making any changes to STAR code.

## STAR Package Structure

```
STAR/
├── star/                  # Core library (star_merge_recover split into modules)
│   ├── __init__.py        # Public API re-exports
│   ├── config.py          # Constants, MERGE_SCHEDULE, thresholds
│   ├── state.py           # STARState class, global singleton
│   ├── attention.py       # Cross-modal text→visual attention scoring
│   ├── prune.py           # Hard token deletion (prune_visual_tokens)
│   ├── forward.py         # Model forward wrapper, apply/remove patches
│   ├── model.py           # load_model_and_data, prepare_input
│   └── utils.py           # setup_logging, reduce_repeated_words
├── scripts/               # Runnable eval scripts
│   ├── eval.py            # Baseline vs STAR comparison
│   └── eval_deepseek.py   # DeepSeek quality evaluation
└── outputs/               # All output files (JSON results, logs)
    ├── eval_results.json
    ├── eval_deepseek.json
    └── eval.log
```
