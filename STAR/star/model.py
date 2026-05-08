"""Model loading and input preparation for STAR evaluation."""

import os
import sys
import json
import logging

log = logging.getLogger("STAR_MERGE")


def load_model_and_data(n_samples: int = None):
    """Load video-SALMONN2+ model and test data. Same config as experiments.py."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    PROJECT_ROOT = "/root/autodl-tmp/video-SALMONN-2/video-SALMONN-2"
    CHECKPOINT_ROOT = os.path.join(PROJECT_ROOT, "checkpoints")
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "video_SALMONN2_plus"))

    from transformers import AutoTokenizer, WhisperFeatureExtractor
    from qwenvl.data.dataset import make_supervised_data_module
    from qwenvl.data.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast
    from qwenvl.train.argument import DataArguments
    from qwenvl.model.modeling_qwen2_5_vl import video_SALMONN2_plus

    # Apply Liger kernels
    from qwenvl.model import modeling_qwen2_5_vl
    from liger_kernel.transformers.qwen2vl_mrope import liger_multimodal_rotary_pos_emb
    from liger_kernel.transformers.rms_norm import LigerRMSNorm
    from liger_kernel.transformers.swiglu import LigerSwiGLUMLP
    modeling_qwen2_5_vl.apply_multimodal_rotary_pos_emb = liger_multimodal_rotary_pos_emb
    modeling_qwen2_5_vl.Qwen2RMSNorm = LigerRMSNorm
    modeling_qwen2_5_vl.Qwen2MLP = LigerSwiGLUMLP

    MODEL_PATH = os.path.join(CHECKPOINT_ROOT, "video_SALMONN2plus_7B_audioAlign")
    PREPROCESSOR_PATH = os.path.join(CHECKPOINT_ROOT, "Qwen2.5-VL-7B-Instruct")
    DATA_DIR = "/root/autodl-tmp/VideoLLaMA2/data/video-SALMONN_2_testset"

    data_args = DataArguments()
    data_args.video_max_frames = 768
    data_args.video_min_frames = 16
    data_args.base_interval = 0.1
    data_args.max_pixels = 61250
    data_args.video_max_frame_pixels = 61250
    data_args.run_test = True
    data_args.image_processor = Qwen2VLImageProcessorFast.from_pretrained(PREPROCESSOR_PATH)
    data_args.audio_processor = WhisperFeatureExtractor(
        feature_size=data_args.feature_size,
        sampling_rate=data_args.sampling_rate,
        hop_length=data_args.hop_length,
        chunk_length=data_args.chunk_length,
    )
    data_args.model_type = "qwen2.5vl"

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, model_max_length=131072, padding_side="right", use_fast=False,
    )

    log.info("Loading model...")
    import torch
    model = video_SALMONN2_plus.from_pretrained(
        MODEL_PATH, attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16, device_map="cpu",
    )
    model.cuda()
    model.eval()

    data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
    dataset = data_module["train_dataset"]

    with open(os.path.join(DATA_DIR, "video_salmonn2_test.json")) as f:
        test_data = json.load(f)

    if n_samples:
        test_data = test_data[:n_samples]

    log.info(f"Model loaded. {len(test_data)} samples.")
    return model, tokenizer, dataset, test_data


def prepare_input(dataset, video_path, prompt, use_audio=True):
    """Prepare input dict for one sample via dataset._get_item()."""
    input_dict = {
        "video": video_path,
        "use_audio": use_audio,
        "conversations": [
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": ""},
        ],
    }
    inputs = dataset._get_item(input_dict)
    for k in ["video", "image", "prompt", "ref", "audio", "use_audio", "should_use"]:
        inputs.pop(k, None)
    return inputs
