# Project Guidelines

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
