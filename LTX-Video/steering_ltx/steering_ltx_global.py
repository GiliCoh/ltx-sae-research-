import argparse
import os
import random
import gc
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from diffusers.utils import logging
from typing import Optional, List, Union
import yaml
from pathlib import Path
import torch
from pathlib import Path
import torch
import imageio
import torch
from pathlib import Path
import random
import json
import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt
import math
from safetensors import safe_open
from PIL import Image
from transformers import (
    T5EncoderModel,
    T5Tokenizer,
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
)
from huggingface_hub import hf_hub_download

from ltx_video.models.autoencoders.causal_video_autoencoder import (
    CausalVideoAutoencoder,
)
from ltx_video.models.transformers.symmetric_patchifier import SymmetricPatchifier
from ltx_video.models.transformers.transformer3d import Transformer3DModel
from ltx_video.pipelines.pipeline_ltx_video import (
    ConditioningItem,
    LTXVideoPipeline,
    LTXMultiScalePipeline,
)
from ltx_video.schedulers.rf import RectifiedFlowScheduler
from ltx_video.utils.skip_layer_strategy import SkipLayerStrategy
from ltx_video.models.autoencoders.latent_upsampler import LatentUpsampler
import ltx_video.pipelines.crf_compressor as crf_compressor

MAX_HEIGHT = 720
MAX_WIDTH = 1280
MAX_NUM_FRAMES = 257

logger = logging.get_logger("LTX-Video")
last_hidden = {
    "groups": {} 
}
# Global config for SAE-based editing inside the transformer blocks
SAE_EDIT_CONFIG = {
    "enabled": False,       # Whether to enable SAE-based editing
    "group_idx": None,      # Which group in the transformer to work on
    "feature_vec": None,    # Feature vector f_ρ from the SAE (decoder column)
    "alpha": 0.0,           # Strength of editing in 'add' mode
    "mode": "add",          # 'add' or 'scale'
    "scale": 1.0,           # In 'scale' mode: how much to multiply the feature vector (e.g. 0.5)
    "apply_cond": True,     # Edit the conditioned stream (index 1)
    "apply_uncond": False,  # Edit the unconditioned stream (index 0)
}
SAE_EDIT_LOG = []




def get_total_gpu_memory():
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return total_memory
    return 0


class SAEInferenceWrapper:
    def __init__(self, ckpt_path: str, device: str = "cuda", dtype=torch.bfloat16):
        print(f"[SAE] Loading checkpoint from {ckpt_path}...")
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
            cfg = checkpoint.get("cfg", {})
        else:
            state_dict = checkpoint
            cfg = {}

        # Load K from config (default 128)
        self.k = cfg.get("k", 128)
        print(f"[SAE] Model configured with k={self.k}")

        # Extract weights
        # In model.py: encoder is nn.Linear(d_model, n_latents) -> weight shape [n_latents, d_model]
        self.encoder = state_dict["encoder.weight"].to(device=device, dtype=dtype)
        self.decoder = state_dict["decoder.weight"].to(device=device, dtype=dtype)
        
        # Biases
        self.pre_bias = state_dict["pre_bias"].to(device=device, dtype=dtype)
        self.latent_bias = state_dict["latent_bias"].to(device=device, dtype=dtype)

        # Ensure correct orientation for matmul: x @ W.T
        # We want input [N, D] @ encoder.T -> [N, Features]
        # If encoder is [Features, D] (standard PyTorch Linear), we can use F.linear or Transpose
        # We will simply transpose here to keep the encode logic simple: x @ encoder
        if self.encoder.shape[1] == self.pre_bias.shape[0]: 
             self.encoder = self.encoder.t() # Now [D, Features]
        
        # Ensure decoder is [D, Features] to easily grab columns
        if self.decoder.shape[0] != self.pre_bias.shape[0]:
             self.decoder = self.decoder.t()

        self.device = device
        self.dtype = dtype

    def encode(self, x: torch.Tensor):
        """
        Runs the exact Forward Pass:
        latents = relu(topk(encoder(x - pre_bias) + latent_bias))
        """
        # 1. Pre-bias subtraction
        x_centered = x - self.pre_bias

        # 2. Linear Encoder + Latent Bias
        # x: [Batch, Tokens, Dim] @ [Dim, Features] -> [Batch, Tokens, Features]
        pre_acts = x_centered @ self.encoder 
        pre_acts += self.latent_bias

        # 3. Top-K
        # Keep only the top k values per token
        topk_vals, topk_inds = torch.topk(pre_acts, k=self.k, dim=-1)
        
        # Create a mask: 1 where indices are in TopK, 0 otherwise
        mask = torch.zeros_like(pre_acts)
        mask.scatter_(-1, topk_inds, 1.0)
        
        # 4. Apply Mask and ReLU
        # Values not in TopK become 0. Values < 0 become 0.
        acts = torch.relu(pre_acts * mask)
        
        return acts

    def get_feature_vector(self, feature_id: int):
        # Return the specific direction from the decoder (column)
        return self.decoder[:, feature_id]


def save_tokens_callback(pipeline, step, timestep, callback_kwargs):
    """
    callback that runs after each diffusion step.
    Corrected to use SAE Encoder for precise activation heatmap.
    """
    import math
    global last_hidden, SAE_EDIT_CONFIG
    
    # Update global config with current step info
    SAE_EDIT_CONFIG["current_step"] = int(step)
    SAE_EDIT_CONFIG["current_timestep"] = float(timestep)
    
    # Filter specific timesteps to save memory/time (Optional)
    selected_timesteps = {1.0, 0.9937, 0.9875, 0.9812, 0.975, 0.9094, 0.725, 0.4219}
    if not any(abs(float(timestep) - t) < 1e-4 for t in selected_timesteps):
        return

    print(f"\n[CALLBACK] >>> timestep t={float(timestep):.4f}")

    groups_info = getattr(pipeline, "_groups", None)
    patchifier = getattr(pipeline, "_patchifier", None)
    latent_height = getattr(pipeline, "_latent_height", None)
    latent_width = getattr(pipeline, "_latent_width", None)

    if not all([groups_info, patchifier, latent_height, latent_width]):
        print(f"[ERROR] Missing pipeline attributes for callback.")
        return

    if "groups" not in last_hidden:
        return

    groups_data = last_hidden["groups"]

    # Init storage if needed
    if not hasattr(pipeline, "_group_feature_maps"):
        pipeline._group_feature_maps = {idx: [] for idx in range(len(groups_info))}
    if not hasattr(pipeline, "_group_feature_maps_meta"):
        pipeline._group_feature_maps_meta = {idx: [] for idx in range(len(groups_info))}

    for g_idx, (start_block, end_block) in enumerate(groups_info):
        group_dict = groups_data.get(g_idx, {})
        tokens_in = group_dict.get("in")
        tokens_out = group_dict.get("out")

        if tokens_in is None or tokens_out is None:
            continue
        
        # Calculate Delta
        tokens_in = tokens_in.to(dtype=torch.float32)
        tokens_out = tokens_out.to(dtype=torch.float32)
        delta_tokens = tokens_out - tokens_in # [B, N, D]

        # Use Conditional stream (index 1) if available
        if delta_tokens.dim() == 3 and delta_tokens.shape[0] >= 2:
            delta_cond = delta_tokens[1].unsqueeze(0)  # [1, N, D]
        else:
            delta_cond = delta_tokens

        # === Feature Heatmap via SAE Encoder (THE FIX) ===
        cfg = SAE_EDIT_CONFIG
        sae_model = cfg.get("sae_model_obj", None)
        target_idx = cfg.get("feature_id", None) # Matches what you set in infer

        if (
            cfg.get("enabled", False)
            and cfg.get("group_idx", None) == g_idx
            and sae_model is not None
            and target_idx is not None
        ):
            with torch.no_grad():
                # 1. Run FULL Encoder (Pre-bias -> Linear -> TopK -> ReLU)
                # delta_cond needs to be on same device as model
                delta_input = delta_cond.to(sae_model.device, dtype=sae_model.dtype)
                
                # Get all activations [1, N, n_features]
                all_acts = sae_model.encode(delta_input)
                
                # 2. Extract specific feature activation [1, N] -> [N]
                feature_act = all_acts[0, :, target_idx]
                
                # 3. Reshape N -> T, H, W for visualization
                N = feature_act.shape[0]
                HW = latent_height * latent_width
                
                if N % HW == 0:
                    T_calc = N // HW
                    proj_3d = feature_act.view(T_calc, latent_height, latent_width).detach().cpu()
                    
                    pipeline._group_feature_maps[g_idx].append(proj_3d)
                    pipeline._group_feature_maps_meta[g_idx].append(
                        {"step": int(step), "timestep": float(timestep)}
                    )
                    print(f"[HEATMAP] Saved exact activation for feature {target_idx}")
                else:
                    print(f"[WARNING] Heatmap reshape mismatch: N={N} vs HxW={HW}")

                # Clean up intermediate tensors immediately
                del delta_input, all_acts, feature_act, proj_3d
        
        # Clean up intermediate tensors after processing each group
        del delta_tokens, delta_cond
        if tokens_in is not None:
            del tokens_in
        if tokens_out is not None:
            del tokens_out

    # Clear last_hidden immediately after processing to free memory during inference
    # This is critical to prevent memory accumulation during the diffusion process
    last_hidden["groups"].clear()
    
    # Periodic memory cleanup during inference (every few steps to reduce fragmentation)
    if int(step) % 2 == 0:  # Clean every 2 steps
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

class SteeringManager:
    def __init__(self, config_path: str, sae_map_path: str = None, device="cuda", dtype=torch.bfloat16):
        self.device = device
        self.dtype = dtype
        self.interventions = {} # Map: group_idx -> list of intervention configs
        self.loaded_saes = {}   # Map: filename -> SAEInferenceWrapper
        
        # 1. טעינת המפה מה-JSON אם סופק נתיב
        self.sae_paths_map = {}
        if sae_map_path:
            self.sae_paths_map = self._load_sae_paths_map(sae_map_path)
        else:
            print("[SteeringManager] No SAE map JSON provided. Will rely solely on YAML paths.")
        
        # 2. טעינת הקונפיגורציה
        self._load_config(config_path)

    def _load_sae_paths_map(self, json_path):
        """Helper to load the JSON map of checkpoints"""
        if not os.path.exists(json_path):
            print(f"[WARNING] SAE Map file not found at {json_path}. Will rely on YAML paths only.")
            return {}
            
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            # Convert list to dict: { "group_00": "path/...", "group_01": "path/..." }
            path_map = {item['group']: item['path'] for item in data}
            print(f"[SteeringManager] Loaded {len(path_map)} checkpoint paths from JSON.")
            return path_map
        except Exception as e:
            print(f"[ERROR] Failed to load SAE map JSON: {e}")
            return {}

    def _load_config(self, config_path):
        print(f"[SteeringManager] Loading config from {config_path}")
        with open(config_path, 'r') as f:
            full_cfg = yaml.safe_load(f)
        
        base_path = Path(full_cfg.get("sae_base_path", ""))
        defaults = full_cfg.get("defaults", {})
        
        for item in full_cfg.get("interventions", []):
            g_idx = item['group_idx']
            
            steps_cfg = item.get("active_steps", "all")
            if steps_cfg == "all":
                active_steps = "all"
            elif isinstance(steps_cfg, list):
                active_steps = set(steps_cfg)
            elif isinstance(steps_cfg, str) and "-" in steps_cfg:
                start, end = map(int, steps_cfg.split("-"))
                active_steps = set(range(start, end + 1))
            else:
                active_steps = set(map(int, str(steps_cfg).split(",")))

            
            group_key = f"group_{g_idx:02d}" 
            
            full_sae_path = None
            
            if group_key in self.sae_paths_map:
                full_sae_path = Path(self.sae_paths_map[group_key])
                print(f"[SteeringManager] Group {g_idx}: Found path in JSON -> {full_sae_path}")
            
            elif 'sae_file' in item:
                fname = item['sae_file']
                full_sae_path = base_path / fname
                print(f"[SteeringManager] Group {g_idx}: Using path from YAML -> {full_sae_path}")
            
            else:
                print(f"[ERROR] No path found for Group {g_idx}. Skipping.")
                continue

            # --- שלב ג: טעינת המודל ---
            if str(full_sae_path) not in self.loaded_saes:
                if not os.path.exists(full_sae_path):
                    print(f"[ERROR] SAE file not found: {full_sae_path}")
                    continue
                self.loaded_saes[str(full_sae_path)] = SAEInferenceWrapper(
                    str(full_sae_path), device=self.device, dtype=self.dtype
                )
            
            # --- שלב ד: שמירת ההתערבות ---
            intervention_data = {
                "sae_model": self.loaded_saes[str(full_sae_path)],
                "active_steps": active_steps,
                "features": item['features'], 
                "mode": item.get("mode", defaults.get("mode", "add")),
                "apply_cond": item.get("apply_cond", defaults.get("apply_cond", True)),
                "apply_uncond": item.get("apply_uncond", defaults.get("apply_uncond", False)),
            }
            
            if g_idx not in self.interventions:
                self.interventions[g_idx] = []
            self.interventions[g_idx].append(intervention_data)
            
            print(f"[SteeringManager] Registered intervention for Group {g_idx}: {len(item['features'])} features")

    def get_steering_vector(self, group_idx, current_step, current_stream_input):
            if group_idx not in self.interventions:
                return None
                
            total_correction = torch.zeros_like(current_stream_input)
            applied_something = False

            for intervention in self.interventions[group_idx]:
                if intervention['active_steps'] != "all":
                    if current_step not in intervention['active_steps']:
                        continue

                sae = intervention['sae_model']
                features = intervention['features']
                
                steering_vec = torch.zeros(sae.decoder.shape[0], device=self.device, dtype=self.dtype)
                
                for feat in features:
                    idx = feat['id']
                    strength = feat['strength']
                    steering_vec += strength * sae.get_feature_vector(idx)
            
                if intervention['mode'] == 'add':
                    steering_vec = steering_vec.view(1, 1, -1)
                    
                    steering_vec = steering_vec.to(total_correction.device) 
                    
                    if intervention['apply_uncond'] and total_correction.shape[0] >= 1: 
                        total_correction[0] += steering_vec.squeeze(0)
                        applied_something = True
                        
                    if intervention['apply_cond'] and total_correction.shape[0] >= 2: 
                        total_correction[1] += steering_vec.squeeze(0)
                        applied_something = True

            return total_correction if applied_something else None

def register_group_hooks(pipeline, group_size: int = 4):

    global last_hidden

    transformer = pipeline.transformer
    manager = getattr(pipeline, "steering_manager", None)

    num_blocks = len(transformer.transformer_blocks)
    groups = []
    start = 0
    while start < num_blocks:
        end = min(start + group_size - 1, num_blocks - 1)
        groups.append((start, end))
        start += group_size

    print(f"[HOOK-SETUP] Groups: {groups}")
    if manager:
        print(f"[HOOK-SETUP] Steering Manager found active with {len(manager.interventions)} interventions.")
    else:
        print("[HOOK-SETUP] No Steering Manager attached to pipeline (steering disabled).")

    if "groups" not in last_hidden:
        last_hidden["groups"] = {}
    else:
        last_hidden["groups"].clear()

    handles = []

    def make_hook(g_idx: int, kind: str):
        def hook(module, inputs, output):
            global last_hidden

            x_stream = inputs[0] if kind == "in" else output

            if not isinstance(x_stream, torch.Tensor):
                print(f"[HOOK][group {g_idx}] {kind}: got non-tensor, type={type(x_stream)}")
                return

            if kind == "out" and manager is not None:
                current_step = SAE_EDIT_CONFIG.get("current_step", 0)
                steering_delta = manager.get_steering_vector(g_idx, current_step, x_stream)
                if steering_delta is not None:
                    x_stream = x_stream + steering_delta

            x_cpu = x_stream.detach().to("cpu", dtype=torch.bfloat16)

            if "groups" not in last_hidden:
                last_hidden["groups"] = {}
            if g_idx not in last_hidden["groups"]:
                last_hidden["groups"][g_idx] = {}

            last_hidden["groups"][g_idx][kind] = x_cpu

            if kind == "out":
                return x_stream

        return hook

    for g_idx, (start_block, end_block) in enumerate(groups):
        h_in = transformer.transformer_blocks[start_block].register_forward_hook(
            make_hook(g_idx, "in")
        )
        h_out = transformer.transformer_blocks[end_block].register_forward_hook(
            make_hook(g_idx, "out")
        )
        handles.append(h_in)
        handles.append(h_out)

    return groups, handles

def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_image_to_tensor_with_resize_and_crop(
    image_input: Union[str, Image.Image],
    target_height: int = 512,
    target_width: int = 768,
    just_crop: bool = False,
) -> torch.Tensor:
    """Load and process an image into a tensor.

    Args:
        image_input: Either a file path (str) or a PIL Image object
        target_height: Desired height of output tensor
        target_width: Desired width of output tensor
        just_crop: If True, only crop the image to the target size without resizing
    """
    if isinstance(image_input, str):
        image = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        image = image_input
    else:
        raise ValueError("image_input must be either a file path or a PIL Image object")

    input_width, input_height = image.size
    aspect_ratio_target = target_width / target_height
    aspect_ratio_frame = input_width / input_height
    if aspect_ratio_frame > aspect_ratio_target:
        new_width = int(input_height * aspect_ratio_target)
        new_height = input_height
        x_start = (input_width - new_width) // 2
        y_start = 0
    else:
        new_width = input_width
        new_height = int(input_width / aspect_ratio_target)
        x_start = 0
        y_start = (input_height - new_height) // 2

    image = image.crop((x_start, y_start, x_start + new_width, y_start + new_height))
    if not just_crop:
        image = image.resize((target_width, target_height))

    image = np.array(image)
    image = cv2.GaussianBlur(image, (3, 3), 0)
    frame_tensor = torch.from_numpy(image).float()
    frame_tensor = crf_compressor.compress(frame_tensor / 255.0) * 255.0
    frame_tensor = frame_tensor.permute(2, 0, 1)
    frame_tensor = (frame_tensor / 127.5) - 1.0
    # Create 5D tensor: (batch_size=1, channels=3, num_frames=1, height, width)
    return frame_tensor.unsqueeze(0).unsqueeze(2)


def calculate_padding(
    source_height: int, source_width: int, target_height: int, target_width: int
) -> tuple[int, int, int, int]:

    # Calculate total padding needed
    pad_height = target_height - source_height
    pad_width = target_width - source_width

    # Calculate padding for each side
    pad_top = pad_height // 2
    pad_bottom = pad_height - pad_top  # Handles odd padding
    pad_left = pad_width // 2
    pad_right = pad_width - pad_left  # Handles odd padding

    # Return padded tensor
    # Padding format is (left, right, top, bottom)
    padding = (pad_left, pad_right, pad_top, pad_bottom)
    return padding


def convert_prompt_to_filename(text: str, max_len: int = 20) -> str:
    # Remove non-letters and convert to lowercase
    clean_text = "".join(
        char.lower() for char in text if char.isalpha() or char.isspace()
    )

    # Split into words
    words = clean_text.split()

    # Build result string keeping track of length
    result = []
    current_length = 0

    for word in words:
        # Add word length plus 1 for underscore (except for first word)
        new_length = current_length + len(word)

        if new_length <= max_len:
            result.append(word)
            current_length += len(word)
        else:
            break

    return "-".join(result)


# Generate output video name
def get_unique_filename(
    base: str,
    ext: str,
    prompt: str,
    seed: int,
    resolution: tuple[int, int, int],
    dir: Path,
    endswith=None,
    index_range=1000,
) -> Path:
    base_filename = f"{base}_{convert_prompt_to_filename(prompt, max_len=30)}_{seed}_{resolution[0]}x{resolution[1]}x{resolution[2]}"
    for i in range(index_range):
        filename = dir / f"{base_filename}_{i}{endswith if endswith else ''}{ext}"
        if not os.path.exists(filename):
            return filename
    raise FileExistsError(
        f"Could not find a unique filename after {index_range} attempts."
    )


def seed_everething(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def main():
    parser = argparse.ArgumentParser(
        description="Load models from separate directories and run the pipeline."
    )

    # Directories
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Path to the folder to save output video, if None will save in outputs/ directory.",
    )
    parser.add_argument("--seed", type=int, default="171198")
    parser.add_argument(
    "--save_feature_heatmap_grid",
    action="store_true",
    help="Save a PNG grid of feature heatmaps for every diffusion step.",
    )
    parser.add_argument(
        "--sae_map_file",
        type=str,
        default=None,
        help="Path to the JSON file containing SAE checkpoint paths per group.",
    )
    # Pipeline parameters
    parser.add_argument(
        "--num_images_per_prompt",
        type=int,
        default=1,
        help="Number of images per prompt",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="Output base directory to save tokens, z0, video, etc."
    )
    parser.add_argument("--topic", type=str, default="")
    parser.add_argument("--labels_static", type=str, default="[]")
    parser.add_argument("--labels_dynamic", type=str, default="[]")
    parser.add_argument(
        "--image_cond_noise_scale",
        type=float,
        default=0.15,
        help="Amount of noise to add to the conditioned image",
    )
    parser.add_argument("--steering_config", type=str, default=None, help="Path to YAML config for SAE steering")
    parser.add_argument(
        "--batch_input_file",
        type=str,
        default=None,
        help="Path to JSON file containing batch jobs. If provided, processes all jobs with model loaded once."
    )
    parser.add_argument(
    "--sae_edit_steps",
        type=str,
        default="all",
        help=(
            "Which diffusion steps to apply SAE edit on. "
            "Use 'all' for all steps, or a comma-separated list of integers, "
            "e.g. '0,1,2' or '40,41,42'."
        ),
    )

    parser.add_argument(
        "--height",
        type=int,
        default=704,
        help="Height of the output video frames. Optional if an input image provided.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1216,
        help="Width of the output video frames. If None will infer from input image.",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=121,
        help="Number of frames to generate in the output video",
    )
    parser.add_argument(
        "--frame_rate", type=int, default=30, help="Frame rate for the output video"
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=None,
        help="Number of inference steps.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device to run inference on. If not specified, will automatically detect and use CUDA or MPS if available, else CPU.",
    )
    parser.add_argument(
        "--pipeline_config",
        type=str,
        default="configs/ltxv-13b-0.9.7-distilled.yaml",
        help="The path to the config file for the pipeline, which contains the parameters for the pipeline",
    )

    # Prompts
    parser.add_argument(
        "--prompt",
        type=str,
        help="Text prompt to guide generation",
    )
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default="worst quality, inconsistent motion, blurry, jittery, distorted",
        help="Negative prompt for undesired features",
    )
    parser.add_argument(
        "--id",
        type=int,
        help="ID of the prompt",
    )

    parser.add_argument(
        "--offload_to_cpu",
        action="store_true", 
        help="Offloading unnecessary computations to CPU.",
    )

    # video-to-video arguments:
    parser.add_argument(
        "--input_media_path",
        type=str,
        default=None,
        help="Path to the input video (or imaage) to be modified using the video-to-video pipeline",
    )
        # ===== SAE-based transformer editing arguments =====
    parser.add_argument(
        "--sae_ckpt",
        type=str,
        default=None,
        help="Path to a trained SAE checkpoint (from train.py). If None, SAE editing is disabled.",
    )
    parser.add_argument(
        "--sae_group",
        type=int,
        default=0,
        help="Index of the transformer group to edit (as printed by register_group_hooks).",
    )
    parser.add_argument(
        "--sae_feature_id",
        type=int,
        default=0,
        help="Index of the SAE feature (decoder column) to use for editing.",
    )
    parser.add_argument(
        "--sae_alpha",
        type=float,
        default=0.0,
        help="Strength of additive SAE editing along the chosen feature direction. "
             "If 0.0, editing is effectively disabled even if sae_ckpt is provided.",
    )

    parser.add_argument(
        "--sae_scale_cond",
        type=float,
        default=None,
        help="Optional override for SAE scale on the conditional stream (batch index 1) in 'scale' mode.",
    )
    parser.add_argument(
        "--sae_scale_uncond",
        type=float,
        default=None,
        help="Optional override for SAE scale on the unconditional stream (batch index 0) in 'scale' mode.",
    )


    parser.add_argument(
        "--sae_mode",
        type=str,
        default="add",
        choices=["add", "scale"],
        help="SAE edit mode: 'add' adds +/- alpha * f; 'scale' rescales the feature "
             "component by sae_scale.",
    )
    parser.add_argument(
        "--sae_scale",
        type=float,
        default=1.0,
        help="Multiplicative factor for SAE edit in 'scale' mode (e.g. 0.5 to halve the feature).",
    )
    parser.add_argument(
        "--sae_apply_cond",
        action="store_true",
        help="If set, apply SAE edit to the conditional stream (batch index 1).",
    )
    parser.add_argument(
        "--sae_apply_uncond",
        action="store_true",
        help="If set, apply SAE edit to the unconditional stream (batch index 0).",
    )


    # Conditioning arguments
    parser.add_argument(
        "--conditioning_media_paths",
        type=str,
        nargs="*",
        help="List of paths to conditioning media (images or videos). Each path will be used as a conditioning item.",
    )
    parser.add_argument(
        "--conditioning_strengths",
        type=float,
        nargs="*",
        help="List of conditioning strengths (between 0 and 1) for each conditioning item. Must match the number of conditioning items.",
    )
    parser.add_argument(
        "--conditioning_start_frames",
        type=int,
        nargs="*",
        help="List of frame indices where each conditioning item should be applied. Must match the number of conditioning items.",
    )

    args = parser.parse_args()
    logger.warning(f"Running generation with arguments: {args}")
    
    # Check for batch mode
    if args.batch_input_file:
        print(f"[BATCH] Batch mode enabled. Loading jobs from {args.batch_input_file}")
        process_batch_jobs(args.batch_input_file, vars(args))
    else:
        # Single inference mode
    infer(**vars(args))


def create_ltx_video_pipeline(
    ckpt_path: str,
    precision: str,
    text_encoder_model_name_or_path: str,
    sampler: Optional[str] = None,
    device: Optional[str] = None,
    enhance_prompt: bool = False,
    offload_to_cpu: bool = False,
    prompt_enhancer_image_caption_model_name_or_path: Optional[str] = None,
    prompt_enhancer_llm_model_name_or_path: Optional[str] = None,
) -> LTXVideoPipeline:
    ckpt_path = Path(ckpt_path)
    assert os.path.exists(
        ckpt_path
    ), f"Ckpt path provided (--ckpt_path) {ckpt_path} does not exist"

    with safe_open(ckpt_path, framework="pt") as f:
        metadata = f.metadata()
        config_str = metadata.get("config")
        configs = json.loads(config_str)
        allowed_inference_steps = configs.get("allowed_inference_steps", None)

    vae = CausalVideoAutoencoder.from_pretrained(ckpt_path)
    transformer = Transformer3DModel.from_pretrained(ckpt_path)

    # Use constructor if sampler is specified, otherwise use from_pretrained
    if sampler == "from_checkpoint" or not sampler:
        scheduler = RectifiedFlowScheduler.from_pretrained(ckpt_path)
    else:
        scheduler = RectifiedFlowScheduler(
            sampler=("Uniform" if sampler.lower() == "uniform" else "LinearQuadratic")
        )

    text_encoder = T5EncoderModel.from_pretrained(
        text_encoder_model_name_or_path, subfolder="text_encoder"
    )
    patchifier = SymmetricPatchifier(patch_size=1)
    tokenizer = T5Tokenizer.from_pretrained(
        text_encoder_model_name_or_path, subfolder="tokenizer"
    )

    transformer = transformer.to(device)
    vae = vae.to(device)

    text_encoder = text_encoder.cpu()

    if enhance_prompt:
        prompt_enhancer_image_caption_model = AutoModelForCausalLM.from_pretrained(
            prompt_enhancer_image_caption_model_name_or_path, trust_remote_code=True
        )
        prompt_enhancer_image_caption_processor = AutoProcessor.from_pretrained(
            prompt_enhancer_image_caption_model_name_or_path, trust_remote_code=True
        )
        prompt_enhancer_llm_model = AutoModelForCausalLM.from_pretrained(
            prompt_enhancer_llm_model_name_or_path,
            torch_dtype="bfloat16",
        )
        prompt_enhancer_llm_tokenizer = AutoTokenizer.from_pretrained(
            prompt_enhancer_llm_model_name_or_path,
        )
    else:
        prompt_enhancer_image_caption_model = None
        prompt_enhancer_image_caption_processor = None
        prompt_enhancer_llm_model = None
        prompt_enhancer_llm_tokenizer = None

    vae = vae.to(torch.bfloat16)
    if precision == "bfloat16" and transformer.dtype != torch.bfloat16:
        transformer = transformer.to(torch.bfloat16)
    text_encoder = text_encoder.to(torch.bfloat16)

    # Use submodels for the pipeline
    submodel_dict = {
        "transformer": transformer,
        "patchifier": patchifier,
        "text_encoder": text_encoder,
        "tokenizer": tokenizer,
        "scheduler": scheduler,
        "vae": vae,
        "prompt_enhancer_image_caption_model": prompt_enhancer_image_caption_model,
        "prompt_enhancer_image_caption_processor": prompt_enhancer_image_caption_processor,
        "prompt_enhancer_llm_model": prompt_enhancer_llm_model,
        "prompt_enhancer_llm_tokenizer": prompt_enhancer_llm_tokenizer,
        "allowed_inference_steps": allowed_inference_steps,
    }
    def _dev(m):
        return next(m.parameters()).device if m is not None else None


    pipeline = LTXVideoPipeline(**submodel_dict)
    
    # Explicitly move to device
    print(f"[PIPELINE] Moving pipeline to device: {device}")
    pipeline = pipeline.to(device)
    
    # Ensure transformer and VAE are on the correct device
    if hasattr(pipeline, "transformer"):
        pipeline.transformer = pipeline.transformer.to(device)
    if hasattr(pipeline, "vae"):
        pipeline.vae = pipeline.vae.to(device)
    
    if getattr(pipeline, "text_encoder", None) is not None:
        pipeline.text_encoder = pipeline.text_encoder.cpu()

    print(f"[DEV] transformer: {_dev(pipeline.transformer)}")
    print(f"[DEV] vae:         {_dev(pipeline.vae)}")
    print(f"[DEV] text_encoder:{_dev(pipeline.text_encoder)}")

    return pipeline

def create_latent_upsampler(latent_upsampler_model_path: str, device: str):
    latent_upsampler = LatentUpsampler.from_pretrained(latent_upsampler_model_path)
    latent_upsampler.to(device)
    latent_upsampler.eval()
    return latent_upsampler

def save_heatmaps_folder(
    output_dir: Path,
    feature_maps: list,
    feature_meta: list | None = None,
    out_folder_name: str = "heatmaps",
):
    if feature_maps is None or len(feature_maps) == 0:
        print("[HEATMAP] No feature maps to save.")
        return

    save_path = output_dir / out_folder_name
    save_path.mkdir(parents=True, exist_ok=True)

    print(f"[HEATMAP] Saving individual heatmaps to: {save_path}")


    all_vals = []
    for m in feature_maps:
        if hasattr(m, "detach"):
            m = m.detach().float().cpu().numpy()
        elif not isinstance(m, np.ndarray):
            m = np.array(m)
        t_mid = m.shape[0] // 2
        all_vals.append(m[t_mid].flatten())
    
    all_vals = np.concatenate(all_vals)
    vmin = float(np.percentile(all_vals, 1))
    vmax = float(np.percentile(all_vals, 99))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    # 3. שמירת כל מפה בנפרד
    for i, m in enumerate(feature_maps):
        if hasattr(m, "detach"):
            m = m.detach().float().cpu().numpy()
        elif not isinstance(m, np.ndarray):
            m = np.array(m)

        t_mid = m.shape[0] // 2
        heatmap_data = np.mean(m, axis=0)

        step_idx = "?"
        timestep = "?"
        if feature_meta and i < len(feature_meta):
            meta = feature_meta[i]
            step_idx = meta.get("step", i)
            timestep = meta.get("timestep", 0.0)

        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(heatmap_data, cmap="jet", vmin=vmin, vmax=vmax)
        ax.axis("off")
        ax.set_title(f"Step: {step_idx} | Timestep: {timestep:.4f}")
        
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        filename = f"step_{int(step_idx):03d}_t_{float(timestep):.4f}.png"
        plt.savefig(save_path / filename, bbox_inches='tight', dpi=150)
        plt.close(fig)

    print(f"[HEATMAP] Done. Saved {len(feature_maps)} images.")

def infer(
    output_path: Optional[str],
    seed: int,
    pipeline_config: str,
    image_cond_noise_scale: float,
    height: Optional[int],
    width: Optional[int],
    num_frames: int,
    frame_rate: int,
    num_inference_steps: int,
    prompt: str,
    negative_prompt: str,
    offload_to_cpu: bool,
    steering_config: Optional[str] = None,
    input_media_path: Optional[str] = None,
    conditioning_media_paths: Optional[List[str]] = None,
    conditioning_strengths: Optional[List[float]] = None,
    conditioning_start_frames: Optional[List[int]] = None,
    device: Optional[str] = None,
    pipeline: Optional[LTXVideoPipeline] = None,
    **kwargs,
):
    # check if pipeline_config is a file
    if not os.path.isfile(pipeline_config):
        raise ValueError(f"Pipeline config file {pipeline_config} does not exist")
    with open(pipeline_config, "r") as f:
        pipeline_params = yaml.safe_load(f)

    if num_inference_steps is not None:
        pipeline_params["num_inference_steps"] = num_inference_steps

    models_dir = "MODEL_DIR"
    # ===== Initialize SAE editing config from CLI arguments (kwargs) =====
    sae_ckpt = kwargs.get("sae_ckpt", None)
    sae_group = kwargs.get("sae_group", 0)
    sae_feature_id = kwargs.get("sae_feature_id", 0)
    sae_alpha = float(kwargs.get("sae_alpha", 0.0))
    sae_mode = kwargs.get("sae_mode", "add")
    sae_scale = float(kwargs.get("sae_scale", 1.0))
    sae_scale_cond = kwargs.get("sae_scale_cond", None)
    sae_scale_uncond = kwargs.get("sae_scale_uncond", None)
    sae_apply_cond = bool(kwargs.get("sae_apply_cond", False))
    sae_apply_uncond = bool(kwargs.get("sae_apply_uncond", False))
    sae_edit_steps_arg = kwargs.get("sae_edit_steps", "all")


    edit_steps = None
    if sae_edit_steps_arg is not None and sae_edit_steps_arg.lower() != "all":
        # example: "0,1,2,10"
        edit_steps = set()
        for part in sae_edit_steps_arg.split(","):
            part = part.strip()
            if not part:
                continue
            edit_steps.add(int(part))


    # ... inside infer function ...

    global SAE_EDIT_CONFIG, SAE_EDIT_LOG
    # Initialize Config
    SAE_EDIT_CONFIG = {
            "enabled": False,
            "group_idx": None,
            "sae_model_obj": None, # Holds the Wrapper
            "feature_id": sae_feature_id,
            "alpha": sae_alpha,
            "mode": sae_mode,
            "scale": sae_scale,
            "scale_cond": float(sae_scale_cond) if sae_scale_cond is not None else None,
            "scale_uncond": float(sae_scale_uncond) if sae_scale_uncond is not None else None,
            "apply_cond": sae_apply_cond,
            "apply_uncond": sae_apply_uncond,
            "edit_steps": edit_steps,
            "current_step": 0,
            "current_timestep": None,
        }
    SAE_EDIT_LOG = []

    if sae_ckpt is not None:
        # Default stream logic
        if not sae_apply_cond and not sae_apply_uncond:
            sae_apply_cond = True
            SAE_EDIT_CONFIG["apply_cond"] = True

        # === CHANGE HERE: Load the Full SAE Wrapper ===
        sae_wrapper = SAEInferenceWrapper(sae_ckpt, device=kwargs.get("device", "cuda"), dtype=torch.bfloat16)
        
        SAE_EDIT_CONFIG["enabled"] = True
        SAE_EDIT_CONFIG["group_idx"] = sae_group
        SAE_EDIT_CONFIG["sae_model_obj"] = sae_wrapper
        SAE_EDIT_CONFIG["feature_id"] = sae_feature_id
        
        print(
            f"[SAE-EDIT] Enabled SAE editing: "
            f"ckpt={sae_ckpt}, group={sae_group}, feature={sae_feature_id}, "
            f"mode={sae_mode}, alpha={sae_alpha}, scale={sae_scale}"
        )
    else:
        print("[SAE-EDIT] SAE editing disabled.")

    # ... rest of the function (load ltxv model etc.)

    # Use the specific model path for the distilled model
    ltxv_model_path = "/home/gilio/LTX-Video-weights/ltxv-13b-0.9.7-distilled.safetensors"
    
    # Check if the model file exists
    if not os.path.isfile(ltxv_model_path):
        raise FileNotFoundError(f"Model file not found at {ltxv_model_path}")
    
    logger.warning(f"Using model: {ltxv_model_path}")

    # Use the spatial upscaler from the local MODEL_DIR
    spatial_upscaler_model_path = "/home/gilio/LTX-Video-weights/ltxv-spatial-upscaler-0.9.7.safetensors"
    
    # Check if the spatial upscaler model file exists
    if not os.path.isfile(spatial_upscaler_model_path):
        raise FileNotFoundError(f"Spatial upscaler model file not found at {spatial_upscaler_model_path}")
    
    logger.warning(f"Using spatial upscaler: {spatial_upscaler_model_path}")

    if kwargs.get("input_image_path", None):
        logger.warning(
            "Please use conditioning_media_paths instead of input_image_path."
        )
        assert not conditioning_media_paths and not conditioning_start_frames
        conditioning_media_paths = [kwargs["input_image_path"]]
        conditioning_start_frames = [0]

    # Validate conditioning arguments
    if conditioning_media_paths:
        # Use default strengths of 1.0
        if not conditioning_strengths:
            conditioning_strengths = [1.0] * len(conditioning_media_paths)
        if not conditioning_start_frames:
            raise ValueError(
                "If `conditioning_media_paths` is provided, "
                "`conditioning_start_frames` must also be provided"
            )
        if len(conditioning_media_paths) != len(conditioning_strengths) or len(
            conditioning_media_paths
        ) != len(conditioning_start_frames):
            raise ValueError(
                "`conditioning_media_paths`, `conditioning_strengths`, "
                "and `conditioning_start_frames` must have the same length"
            )
        if any(s < 0 or s > 1 for s in conditioning_strengths):
            raise ValueError("All conditioning strengths must be between 0 and 1")
        if any(f < 0 or f >= num_frames for f in conditioning_start_frames):
            raise ValueError(
                f"All conditioning start frames must be between 0 and {num_frames-1}"
            )

    seed_everething(seed)
    if offload_to_cpu and not torch.cuda.is_available():
        logger.warning(
            "offload_to_cpu is set to True, but offloading will not occur since the model is already running on CPU."
        )
        offload_to_cpu = False
    else:
        offload_to_cpu = False

    if output_path:
        base_output = Path(output_path)
    else:
        base_output = Path("outputs") / datetime.today().strftime("%Y-%m-%d")

    unique_name = str(kwargs.get("id", "NA"))
    output_dir = base_output / unique_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save prompt
    with open(output_dir / "prompt.txt", "w") as f:
        f.write(f"Prompt: {prompt}\n")
        f.write(f"Negative Prompt: {negative_prompt}\n")
        f.write(f"Video ID: {unique_name}\n")
    metadata = {
    "id": unique_name,
    "topic": kwargs.get("topic", ""),
    "labels_static": json.loads(kwargs.get("labels_static", "[]")),
    "labels_dynamic": json.loads(kwargs.get("labels_dynamic", "[]")),
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"[INFO] Saved metadata to {output_dir/'metadata.json'}")
    # Adjust dimensions to be divisible by 32 and num_frames to be (N * 8 + 1)
    height_padded = ((height - 1) // 32 + 1) * 32
    width_padded = ((width - 1) // 32 + 1) * 32
    num_frames_padded = ((num_frames - 2) // 8 + 1) * 8 + 1

    padding = calculate_padding(height, width, height_padded, width_padded)

    logger.warning(
        f"Padded dimensions: {height_padded}x{width_padded}x{num_frames_padded}"
    )

    prompt_enhancement_words_threshold = pipeline_params[
        "prompt_enhancement_words_threshold"
    ]

    prompt_word_count = len(prompt.split())
    enhance_prompt = (
        prompt_enhancement_words_threshold > 0
        and prompt_word_count < prompt_enhancement_words_threshold
    )

    if prompt_enhancement_words_threshold > 0 and not enhance_prompt:
        logger.info(
            f"Prompt has {prompt_word_count} words, which exceeds the threshold of {prompt_enhancement_words_threshold}. Prompt enhancement disabled."
        )

    # Extract precision and other params (needed regardless of whether pipeline is provided)
    precision = pipeline_params["precision"]
    text_encoder_model_name_or_path = pipeline_params["text_encoder_model_name_or_path"]
    sampler = pipeline_params["sampler"]
    prompt_enhancer_image_caption_model_name_or_path = pipeline_params[
        "prompt_enhancer_image_caption_model_name_or_path"
    ]
    prompt_enhancer_llm_model_name_or_path = pipeline_params[
        "prompt_enhancer_llm_model_name_or_path"
    ]

    # Load pipeline only if not provided (for batch processing optimization)
    if pipeline is None:
        print(f"[INFER] Loading pipeline from {ltxv_model_path}...")
    pipeline = create_ltx_video_pipeline(
        ckpt_path=ltxv_model_path,
        offload_to_cpu=offload_to_cpu,
        precision=precision,
        text_encoder_model_name_or_path=text_encoder_model_name_or_path,
        sampler=sampler,
        device=kwargs.get("device", get_device()),
        enhance_prompt=enhance_prompt,
        prompt_enhancer_image_caption_model_name_or_path=prompt_enhancer_image_caption_model_name_or_path,
        prompt_enhancer_llm_model_name_or_path=prompt_enhancer_llm_model_name_or_path,
    )
        print(f"[INFER] Pipeline loaded successfully")
    else:
        print(f"[INFER] Using provided pipeline (batch mode)")
    
    # Setup steering manager and hooks (may be different for each job in batch)
    # Remove existing hooks if any
    if hasattr(pipeline, "_group_hooks") and pipeline._group_hooks:
        for h in pipeline._group_hooks:
            h.remove()
        pipeline._group_hooks = []
    
    if steering_config:
        sae_map_file = kwargs.get("sae_map_file", None)
        print(f"[INFO] Initializing Steering Manager from {steering_config}")
        pipeline.steering_manager = SteeringManager(steering_config,
        sae_map_path=sae_map_file,
        device=pipeline.device)
    else:
        pipeline.steering_manager = None
    
    groups_info, group_hooks = register_group_hooks(pipeline, group_size=4)
    pipeline._groups = groups_info
    pipeline._group_hooks = group_hooks  # Store hooks for cleanup

    

    if pipeline_params.get("pipeline_type", None) == "multi-scale":
        if not spatial_upscaler_model_path:
            raise ValueError(
                "spatial upscaler model path is missing from pipeline config file and is required for multi-scale rendering"
            )
        latent_upsampler = create_latent_upsampler(
            spatial_upscaler_model_path, pipeline.device
        )
        pipeline = LTXMultiScalePipeline(pipeline,inner_pipeline=pipeline, latent_upsampler=latent_upsampler)
        pipeline.enable_sequential_cpu_offload()

    media_item = None
    if input_media_path:
        media_item = load_media_file(
            media_path=input_media_path,
            height=height,
            width=width,
            max_frames=num_frames_padded,
            padding=padding,
        )

    conditioning_items = (
        prepare_conditioning(
            conditioning_media_paths=conditioning_media_paths,
            conditioning_strengths=conditioning_strengths,
            conditioning_start_frames=conditioning_start_frames,
            height=height,
            width=width,
            num_frames=num_frames,
            padding=padding,
            pipeline=pipeline,
        )
        if conditioning_media_paths
        else None
    )

    stg_mode = pipeline_params.get("stg_mode", "attention_values")
    del pipeline_params["stg_mode"]
    if stg_mode.lower() == "stg_av" or stg_mode.lower() == "attention_values":
        skip_layer_strategy = SkipLayerStrategy.AttentionValues
    elif stg_mode.lower() == "stg_as" or stg_mode.lower() == "attention_skip":
        skip_layer_strategy = SkipLayerStrategy.AttentionSkip
    elif stg_mode.lower() == "stg_r" or stg_mode.lower() == "residual":
        skip_layer_strategy = SkipLayerStrategy.Residual
    elif stg_mode.lower() == "stg_t" or stg_mode.lower() == "transformer_block":
        skip_layer_strategy = SkipLayerStrategy.TransformerBlock
    else:
        raise ValueError(f"Invalid spatiotemporal guidance mode: {stg_mode}")

    # Prepare input for the pipeline
    sample = {
        "prompt": prompt,
        "prompt_attention_mask": None,
        "negative_prompt": negative_prompt,
        "negative_prompt_attention_mask": None,
    }

    device = device or get_device()
    print(f"[DEBUG] device: {device}")
    gen_device = next(pipeline.transformer.parameters()).device
    generator = torch.Generator(device=gen_device).manual_seed(seed)
    pipeline._output_dir = output_dir
    pipeline._last_prompt = prompt
    pipeline._num_frames = num_frames
    pipeline._height = height
    pipeline._width = width
    pipeline._patchifier = pipeline.patchifier
    pipeline._latent_height = height_padded // pipeline.vae_scale_factor
    pipeline._latent_width = width_padded // pipeline.vae_scale_factor
    pipeline._id = kwargs.get("id", None)
    pipeline._groups = groups_info
    pipeline._group_feature_maps_meta = {g_idx: [] for g_idx in range(len(groups_info))}
    if not hasattr(pipeline, "_patch_coords"):
        all_hw = [(h, w) for h in range(pipeline._latent_height) for w in range(pipeline._latent_width)]
        pipeline._patch_coords = random.sample(all_hw, 7)
    
    # Generate images with error handling for OOM
    try:
    images = pipeline(
        **pipeline_params,
        skip_layer_strategy=skip_layer_strategy,
        generator=generator,
        output_type="pt",
        callback_on_step_end=save_tokens_callback,
        height=height_padded,
        width=width_padded,
        num_frames=num_frames_padded,
        frame_rate=frame_rate,
        **sample,
        media_items=media_item,
        conditioning_items=conditioning_items,
        is_video=True,
        vae_per_channel_normalize=True,
        image_cond_noise_scale=image_cond_noise_scale,
        mixed_precision=(precision == "mixed_precision"),
        offload_to_cpu=offload_to_cpu,
        device=device,
        enhance_prompt=enhance_prompt,
        output_path=output_dir,

    ).images
    except torch.cuda.OutOfMemoryError as e:
        # If OOM occurs, try to free memory and re-raise with helpful message
        print(f"[ERROR] CUDA OOM during inference. Attempting emergency cleanup...")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
            torch.cuda.empty_cache()
        raise RuntimeError(
            f"CUDA OOM Error: {e}\n"
            f"Try: 1) Reduce num_frames/height/width, 2) Set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, "
            f"3) Process fewer jobs per batch"
        ) from e

    # Crop the padded images to the desired resolution and number of frames
    (pad_left, pad_right, pad_top, pad_bottom) = padding
    pad_bottom = -pad_bottom
    pad_right = -pad_right
    if pad_bottom == 0:
        pad_bottom = images.shape[3]
    if pad_right == 0:
        pad_right = images.shape[4]
    images = images[:, :, :num_frames, pad_top:pad_bottom, pad_left:pad_right]

    for i in range(images.shape[0]):
        # Gathering from B, C, F, H, W to C, F, H, W and then permuting to F, H, W, C
        # Move to CPU immediately to free GPU memory
        image_slice = images[i].permute(1, 2, 3, 0).cpu().float().numpy()
        video_np = image_slice
        # Delete the GPU tensor slice reference
        del image_slice
        # Unnormalizing images to [0, 255] range
        video_np = (video_np * 255).astype(np.uint8)
        fps = frame_rate
        height, width = video_np.shape[1:3]
        # In case a single image is generated
        if video_np.shape[0] == 1:
            output_filename = get_unique_filename(
                f"image_output_{i}",
                ".png",
                prompt=prompt,
                seed=seed,
                resolution=(height, width, num_frames),
                dir=output_dir,
            )
            imageio.imwrite(output_filename, video_np[0])
        else:
            output_filename = get_unique_filename(
                f"video_output_{i}",
                ".mp4",
                prompt=prompt,
                seed=seed,
                resolution=(height, width, num_frames),
                dir=output_dir,
            )

            # Write video
            with imageio.get_writer(output_filename, fps=fps) as video:
                for frame in video_np:
                    video.append_data(frame)

            logger.warning(f"Output saved to {output_filename}")
            
            # Delete video_np to free memory
            del video_np
    
    # Delete images tensor immediately after saving to free GPU memory
    # This is critical for batch processing to prevent OOM
    del images
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if kwargs.get("save_feature_heatmap_grid", False):
        try:
            g = SAE_EDIT_CONFIG.get("group_idx", 0)

            maps = getattr(pipeline, "_group_feature_maps", {}).get(g, [])
            meta = getattr(pipeline, "_group_feature_maps_meta", {}).get(g, [])

            save_heatmaps_folder(
                output_dir=output_dir,  
                feature_maps=maps,
                feature_meta=meta,
                out_folder_name="heatmaps_sae" 
            )
        except Exception as e:
            print(f"[HEATMAP] Failed to save heatmap grid: {e}")

    # Remove hooks (use stored hooks if available, otherwise use parameter)
    hooks_to_remove = getattr(pipeline, "_group_hooks", None) or group_hooks
    if hooks_to_remove:
        for h in hooks_to_remove:
        h.remove()
        if hasattr(pipeline, "_group_hooks"):
            pipeline._group_hooks = []
    print("[INFO] Removed all group hooks.")


def prepare_conditioning(
    conditioning_media_paths: List[str],
    conditioning_strengths: List[float],
    conditioning_start_frames: List[int],
    height: int,
    width: int,
    num_frames: int,
    padding: tuple[int, int, int, int],
    pipeline: LTXVideoPipeline,
) -> Optional[List[ConditioningItem]]:
    """Prepare conditioning items based on input media paths and their parameters.

    Args:
        conditioning_media_paths: List of paths to conditioning media (images or videos)
        conditioning_strengths: List of conditioning strengths for each media item
        conditioning_start_frames: List of frame indices where each item should be applied
        height: Height of the output frames
        width: Width of the output frames
        num_frames: Number of frames in the output video
        padding: Padding to apply to the frames
        pipeline: LTXVideoPipeline object used for condition video trimming

    Returns:
        A list of ConditioningItem objects.
    """
    conditioning_items = []
    for path, strength, start_frame in zip(
        conditioning_media_paths, conditioning_strengths, conditioning_start_frames
    ):
        num_input_frames = orig_num_input_frames = get_media_num_frames(path)
        if hasattr(pipeline, "trim_conditioning_sequence") and callable(
            getattr(pipeline, "trim_conditioning_sequence")
        ):
            num_input_frames = pipeline.trim_conditioning_sequence(
                start_frame, orig_num_input_frames, num_frames
            )
        if num_input_frames < orig_num_input_frames:
            logger.warning(
                f"Trimming conditioning video {path} from {orig_num_input_frames} to {num_input_frames} frames."
            )

        media_tensor = load_media_file(
            media_path=path,
            height=height,
            width=width,
            max_frames=num_input_frames,
            padding=padding,
            just_crop=True,
        )
        conditioning_items.append(ConditioningItem(media_tensor, start_frame, strength))
    return conditioning_items


def get_media_num_frames(media_path: str) -> int:
    is_video = any(
        media_path.lower().endswith(ext) for ext in [".mp4", ".avi", ".mov", ".mkv"]
    )
    num_frames = 1
    if is_video:
        reader = imageio.get_reader(media_path)
        num_frames = reader.count_frames()
        reader.close()
    return num_frames


def load_media_file(
    media_path: str,
    height: int,
    width: int,
    max_frames: int,
    padding: tuple[int, int, int, int],
    just_crop: bool = False,
) -> torch.Tensor:
    is_video = any(
        media_path.lower().endswith(ext) for ext in [".mp4", ".avi", ".mov", ".mkv"]
    )
    if is_video:
        reader = imageio.get_reader(media_path)
        num_input_frames = min(reader.count_frames(), max_frames)

        # Read and preprocess the relevant frames from the video file.
        frames = []
        for i in range(num_input_frames):
            frame = Image.fromarray(reader.get_data(i))
            frame_tensor = load_image_to_tensor_with_resize_and_crop(
                frame, height, width, just_crop=just_crop
            )
            frame_tensor = torch.nn.functional.pad(frame_tensor, padding)
            frames.append(frame_tensor)
        reader.close()

        # Stack frames along the temporal dimension
        media_tensor = torch.cat(frames, dim=2)
    else:  # Input image
        media_tensor = load_image_to_tensor_with_resize_and_crop(
            media_path, height, width, just_crop=just_crop
        )
        media_tensor = torch.nn.functional.pad(media_tensor, padding)
    return media_tensor


def cleanup_pipeline_memory(pipeline, aggressive=False):
    """
    Aggressively clean up pipeline memory to prevent CUDA OOM errors.
    Clears feature maps, hidden states, and intermediate tensors.
    
    Args:
        pipeline: The pipeline to clean up
        aggressive: If True, performs more aggressive cleanup including text encoder cache
    """
    print("[CLEANUP] Starting aggressive memory cleanup...")
    
    # Clear feature maps (these can be very large)
    if hasattr(pipeline, "_group_feature_maps"):
        for g_idx in list(pipeline._group_feature_maps.keys()):
            maps = pipeline._group_feature_maps[g_idx]
            if isinstance(maps, list):
                for m in maps:
                    if isinstance(m, torch.Tensor):
                        del m
                maps.clear()
        pipeline._group_feature_maps.clear()
        # Don't delete the attribute, just clear it (needed for next job)
        # del pipeline._group_feature_maps
    
    if hasattr(pipeline, "_group_feature_maps_meta"):
        for g_idx in list(pipeline._group_feature_maps_meta.keys()):
            pipeline._group_feature_maps_meta[g_idx] = []
        pipeline._group_feature_maps_meta.clear()
    
    # Clear last_hidden global state (contains intermediate activations)
    global last_hidden
    if "groups" in last_hidden:
        for g_idx in list(last_hidden["groups"].keys()):
            group_data = last_hidden["groups"][g_idx]
            if isinstance(group_data, dict):
                for key in list(group_data.keys()):
                    tensor = group_data[key]
                    if isinstance(tensor, torch.Tensor):
                        del tensor
                group_data.clear()
        last_hidden["groups"].clear()
    
    # Clear SAE edit config if it has tensors
    global SAE_EDIT_CONFIG
    if "feature_vec" in SAE_EDIT_CONFIG and SAE_EDIT_CONFIG["feature_vec"] is not None:
        if isinstance(SAE_EDIT_CONFIG["feature_vec"], torch.Tensor):
            del SAE_EDIT_CONFIG["feature_vec"]
        SAE_EDIT_CONFIG["feature_vec"] = None
    
    # Clear steering manager cached data if it exists
    if hasattr(pipeline, "steering_manager") and pipeline.steering_manager is not None:
        if hasattr(pipeline.steering_manager, "_cached_vectors"):
            pipeline.steering_manager._cached_vectors.clear()
        # Clear loaded SAEs cache if possible (but keep them loaded)
        # Don't unload SAEs as they're needed for next job
    
    # Clear any cached outputs on pipeline
    for attr in ["_last_output", "_cached_tokens", "_last_hidden_states", "_intermediate_outputs", "_cached_embeddings"]:
        if hasattr(pipeline, attr):
            val = getattr(pipeline, attr)
            if isinstance(val, torch.Tensor):
                del val
            elif isinstance(val, (list, dict)):
                if isinstance(val, list):
                    for item in val:
                        if isinstance(item, torch.Tensor):
                            del item
                val.clear()
            try:
                delattr(pipeline, attr)
            except:
                pass
    
    # Aggressive cleanup: Clear text encoder cache if available
    if aggressive and hasattr(pipeline, "text_encoder") and pipeline.text_encoder is not None:
        # Text encoder is on CPU, but clear any cached states
        if hasattr(pipeline.text_encoder, "_cached_hidden_states"):
            delattr(pipeline.text_encoder, "_cached_hidden_states")
    
    # Clear transformer cache if it exists
    if hasattr(pipeline, "transformer"):
        # Clear any cached attention states
        for module in pipeline.transformer.modules():
            if hasattr(module, "_cached_attention"):
                delattr(module, "_cached_attention")
            if hasattr(module, "_cached_hidden_states"):
                delattr(module, "_cached_hidden_states")
    
    # Python garbage collection (force collection of unreferenced objects)
    gc.collect()
    
    # Clear CUDA cache and synchronize
    if torch.cuda.is_available():
        # Multiple empty_cache calls can help with fragmentation
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()  # Second call to ensure cleanup
        
        # Get memory stats
        allocated = torch.cuda.memory_allocated() / (1024**3)
        reserved = torch.cuda.memory_reserved() / (1024**3)
        max_allocated = torch.cuda.max_memory_allocated() / (1024**3)
        print(f"[CLEANUP] CUDA memory - Allocated: {allocated:.2f} GiB, Reserved: {reserved:.2f} GiB, Peak: {max_allocated:.2f} GiB")
        
        # Reset peak stats for next job
        torch.cuda.reset_peak_memory_stats()
        
        # Warn if memory is still high
        if allocated > 40.0:  # More than 40 GiB
            print(f"[WARNING] Memory usage still high ({allocated:.2f} GiB). Consider reducing batch size or using CPU offloading.")
            print(f"[WARNING] Try setting: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
    
    print("[CLEANUP] Memory cleanup complete.")


def process_batch_jobs(batch_file: str, base_kwargs: dict):
    """
    Process a batch of inference jobs with model loaded once.
    
    Args:
        batch_file: Path to JSON file containing list of jobs
        base_kwargs: Base keyword arguments for inference (pipeline_config, device, etc.)
    """
    import json
    from pathlib import Path
    
    # Set PyTorch CUDA allocator config to reduce fragmentation
    if torch.cuda.is_available():
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        print(f"[BATCH] Set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to reduce fragmentation")
    
    print(f"[BATCH] Loading batch jobs from {batch_file}")
    with open(batch_file, 'r') as f:
        jobs = json.load(f)
    
    print(f"[BATCH] Found {len(jobs)} jobs to process")
    
    if not jobs:
        print("[BATCH] No jobs to process")
        return
    
    # Get pipeline config
    pipeline_config = base_kwargs.get("pipeline_config")
    if not pipeline_config:
        raise ValueError("pipeline_config must be provided in base_kwargs")
    
    # Load pipeline ONCE at the beginning
    print(f"\n{'='*60}")
    print(f"[BATCH] Loading pipeline ONCE for all {len(jobs)} jobs...")
    print(f"{'='*60}")
    
    # Load pipeline config
    if not os.path.isfile(pipeline_config):
        raise ValueError(f"Pipeline config file {pipeline_config} does not exist")
    
    with open(pipeline_config, "r") as f:
        pipeline_params = yaml.safe_load(f)
    
    # Get model paths
    ltxv_model_path = "/home/gilio/LTX-Video-weights/ltxv-13b-0.9.7-distilled.safetensors"
    if not os.path.isfile(ltxv_model_path):
        raise FileNotFoundError(f"Model file not found at {ltxv_model_path}")
    
    # Extract pipeline creation parameters
    precision = pipeline_params["precision"]
    text_encoder_model_name_or_path = pipeline_params["text_encoder_model_name_or_path"]
    sampler = pipeline_params["sampler"]
    prompt_enhancer_image_caption_model_name_or_path = pipeline_params[
        "prompt_enhancer_image_caption_model_name_or_path"
    ]
    prompt_enhancer_llm_model_name_or_path = pipeline_params[
        "prompt_enhancer_llm_model_name_or_path"
    ]
    
    # Determine prompt enhancement (use default threshold)
    prompt_enhancement_words_threshold = pipeline_params.get("prompt_enhancement_words_threshold", 0)
    enhance_prompt = prompt_enhancement_words_threshold > 0
    
    # Determine device - prefer cuda if available
    device = base_kwargs.get("device", None)
    if device is None:
        device = get_device()
    # Ensure we use cuda if available, even if device wasn't explicitly set
    if torch.cuda.is_available() and device != "cuda":
        print(f"[BATCH] CUDA available but device was '{device}', switching to 'cuda'")
        device = "cuda"
    
    print(f"[BATCH] Using device: {device}")
    
    # Load the pipeline once
    print(f"[BATCH] Loading LTX Video pipeline...")
    shared_pipeline = create_ltx_video_pipeline(
        ckpt_path=ltxv_model_path,
        offload_to_cpu=base_kwargs.get("offload_to_cpu", False),
        precision=precision,
        text_encoder_model_name_or_path=text_encoder_model_name_or_path,
        sampler=sampler,
        device=device,
        enhance_prompt=enhance_prompt,
        prompt_enhancer_image_caption_model_name_or_path=prompt_enhancer_image_caption_model_name_or_path,
        prompt_enhancer_llm_model_name_or_path=prompt_enhancer_llm_model_name_or_path,
    )
    
    # Verify device placement and print progress
    def _dev(m):
        return next(m.parameters()).device if m is not None else None
    
    print(f"[BATCH] Pipeline loaded successfully!")
    print(f"[BATCH] Device verification:")
    print(f"  [DEV] transformer: {_dev(shared_pipeline.transformer)}")
    print(f"  [DEV] vae:         {_dev(shared_pipeline.vae)}")
    print(f"  [DEV] text_encoder: {_dev(shared_pipeline.text_encoder)}")
    print(f"[BATCH] Will reuse pipeline for all {len(jobs)} jobs.")
    
    # Process each job with the shared pipeline
    successful = 0
    failed = 0
    
    for job_idx, job in enumerate(jobs):
        print(f"\n{'='*60}")
        print(f"[BATCH] Processing job {job_idx+1}/{len(jobs)}")
        print(f"{'='*60}")
        print(f"  ID: {job.get('id', 'N/A')}")
        print(f"  Prompt: {job.get('prompt', 'N/A')[:60]}...")
        print(f"  Seed: {job.get('seed', 'N/A')}")
        print(f"  Config: {job.get('config_path', 'N/A')}")
        print(f"  Output: {job.get('output_path', 'N/A')}")
        progress_pct = int(100 * (job_idx + 1) / len(jobs))
        print(f"  Progress: [{job_idx+1}/{len(jobs)}] ({progress_pct}%)")
        
        try:
            # Merge job-specific parameters with base kwargs
            job_kwargs = base_kwargs.copy()
            job_kwargs.update({
                "output_path": job.get("output_path"),
                "seed": job.get("seed"),
                "prompt": job.get("prompt"),
                "steering_config": job.get("config_path"),
                "id": job.get("id"),
                "height": job.get("height", base_kwargs.get("height", 704)),
                "width": job.get("width", base_kwargs.get("width", 1216)),
                "num_frames": job.get("num_frames", base_kwargs.get("num_frames", 121)),
                "num_inference_steps": job.get("num_inference_steps", base_kwargs.get("num_inference_steps", 8)),
            })
            
            # Add SAE map file if provided
            if "sae_map_file" in job:
                job_kwargs["sae_map_file"] = job["sae_map_file"]
            elif "sae_map_file" in base_kwargs:
                job_kwargs["sae_map_file"] = base_kwargs["sae_map_file"]
            
            # Call infer with the shared pipeline (model loaded once!)
            infer(pipeline=shared_pipeline, **job_kwargs)
            successful += 1
            print(f"  [BATCH] Job {job_idx+1} completed successfully")
            
            # Aggressive memory cleanup after each job to prevent OOM
            if job_idx < len(jobs) - 1:  # Don't cleanup after last job
                print(f"  [BATCH] Cleaning up memory before next job...")
                cleanup_pipeline_memory(shared_pipeline, aggressive=True)
            
        except Exception as e:
            failed += 1
            print(f"  [BATCH] Job {job_idx+1} failed: {e}")
            import traceback
            traceback.print_exc()
            
            # Cleanup even on failure to free memory (aggressive)
            cleanup_pipeline_memory(shared_pipeline, aggressive=True)
            continue
    
    print(f"\n{'='*60}")
    print(f"[BATCH] Batch processing complete")
    print(f"  Successful: {successful}/{len(jobs)}")
    print(f"  Failed: {failed}/{len(jobs)}")
    print(f"{'='*60}")
    print(f"[BATCH] Model was loaded ONCE and reused for all {len(jobs)} jobs!")


if __name__ == "__main__":
    print("Starting inference...")  
    main()