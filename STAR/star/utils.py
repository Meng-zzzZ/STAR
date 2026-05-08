"""Shared utilities: logging setup and text cleaning."""

import sys
import re
import logging
import os


def setup_logging(log_path: str = None):
    """Configure STAR logger with file and stream handlers.

    Args:
        log_path: path to log file. Default: STAR/outputs/star_eval.log
    """
    if log_path is None:
        STAR_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        log_path = os.path.join(STAR_DIR, "outputs", "star_eval.log")

    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger("STAR_MERGE")


def get_logger():
    return logging.getLogger("STAR_MERGE")


def reduce_repeated_words(text):
    """Reduce repeated word patterns (matching eval.py logic)."""
    for pattern_len in range(1, 50):
        p = "." * pattern_len
        text = re.sub(f'({p})' + r'\1{4,200}', r'\1', text)
    for pattern_len in range(50, 100):
        p = "." * pattern_len
        text = re.sub(f'({p})' + r'\1{3,200}', r'\1', text)
    return text
