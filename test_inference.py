# conda activate videollama2_env && python /root/autodl-tmp/video-SALMONN-2/test_inference.py
import sys
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
from pathlib import Path


PROJECT_ROOT = "/root/autodl-tmp/video-SALMONN-2/video-SALMONN-2"
CHECKPOINT_ROOT = os.path.join(PROJECT_ROOT, "checkpoints")
sys.path.insert(0, os.path.join(PROJECT_ROOT, "video_SALMONN2_plus"))

import torch
from transformers import AutoTokenizer, WhisperFeatureExtractor

from qwenvl.model.modeling_qwen2_5_vl import video_SALMONN2_plus
from qwenvl.data.dataset import make_supervised_data_module
from qwenvl.data.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast
from qwenvl.train.argument import DataArguments

from liger_kernel.transformers.qwen2vl_mrope import liger_multimodal_rotary_pos_emb
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from liger_kernel.transformers.swiglu import LigerSwiGLUMLP

# Apply Liger kernels
from qwenvl.model import modeling_qwen2_5_vl
modeling_qwen2_5_vl.apply_multimodal_rotary_pos_emb = liger_multimodal_rotary_pos_emb
modeling_qwen2_5_vl.Qwen2RMSNorm = LigerRMSNorm
modeling_qwen2_5_vl.Qwen2MLP = LigerSwiGLUMLP
print("Liger kernels applied")

MODEL_PATH = os.path.join(CHECKPOINT_ROOT, "video_SALMONN2plus_7B_audioAlign")
PREPROCESSOR_PATH = os.path.join(CHECKPOINT_ROOT, "Qwen2.5-VL-7B-Instruct")

# Build data_args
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
print("Data args ready")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    model_max_length=131072,
    padding_side="right",
    use_fast=False,
)
print("Tokenizer loaded")

# Load model
print("Loading model...")
model = video_SALMONN2_plus.from_pretrained(
    MODEL_PATH,
    attn_implementation="flash_attention_2",
    torch_dtype=torch.bfloat16,
    device_map="cpu",
)
model.cuda()
model.eval()
print("Model loaded")

# Prepare dataset
data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
test_data = data_module["train_dataset"]

VIDEO_PATH = "/root/autodl-tmp/VideoLLaMA2/data/charades_sta/videos/Charades_v1_480/3MSZA.mp4"

input_dict = {
    "video": VIDEO_PATH,
    "use_audio": True,
    "conversations": [
        {
            "from": "human",
            "value": "<video>\nProvide a comprehensive description of all the content in the video, leaving out no details. Be sure to include as much of the audio information as possible, and ensure that your descriptions of the audio and video are closely aligned."
        },
        {
            "from": "gpt",
            "value": ""
        }
    ]
}

print(f"Processing video: {VIDEO_PATH}")
inputs = test_data._get_item(input_dict)
inputs.pop("video", None)
inputs.pop("image", None)
inputs.pop("prompt", None)
inputs.pop("ref", None)
inputs.pop("audio", None)
inputs.pop("use_audio", False)
inputs.pop("should_use", True)
inputs = {k: v.to(f"cuda:{torch.cuda.current_device()}") for k, v in inputs.items() if isinstance(v, torch.Tensor)}
print(f"input_ids shape: {inputs['input_ids'].shape}")

# Generate
print("Generating...")
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=1024,
        do_sample=False,
    )

output_trimmed = outputs[0, len(inputs["input_ids"][0]):]
output_text = tokenizer.decode(output_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
print(f"\n{'='*60}")
print("RESULT:")
print(output_text)
print(f"{'='*60}")
