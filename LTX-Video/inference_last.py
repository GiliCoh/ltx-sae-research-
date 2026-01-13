import argparse
import os
import random
from datetime import datetime
from pathlib import Path
from diffusers.utils import logging
from typing import Optional, List, Union
import yaml
import torch
import imageio
import json
import numpy as np
import cv2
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

logger = logging.get_logger("LTX-Video")
last_hidden = {
    "groups": {} 
}

def get_total_gpu_memory():
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return total_memory
    return 0

def save_tokens_callback(pipeline, step, timestep, callback_kwargs):
    """
    callback runs at the end of each diffusion step.
    Saves deltas ONLY at the last step of inference.
    """
    import math
    global last_hidden

    # Check if this is the last step
    total_steps = getattr(pipeline, "num_inference_steps", None)
    
    # Debug print only if None (to confirm the fix worked)
    if total_steps is None:
        print(f"[CALLBACK-ERROR] pipeline.num_inference_steps is None! Step: {step}")
        return

    # If we are not at the last step (0-indexed), return.
    if step < total_steps - 1:
        return

    print(f"\n[CALLBACK] >>> Last Step Detected! (step={step}, t={float(timestep):.4f}) - Saving Deltas.")

    groups_info = getattr(pipeline, "_groups", None)
    if groups_info is None:
        print("[ERROR] _groups not found on pipeline (did we call register_group_hooks?).")
        return

    patchifier = getattr(pipeline, "_patchifier", None)
    latent_height = getattr(pipeline, "_latent_height", None)
    latent_width = getattr(pipeline, "_latent_width", None)

    if patchifier is None or latent_height is None or latent_width is None:
        print(f"[ERROR] Missing patchifier or latent dimensions.")
        return

    if "groups" not in last_hidden:
        print(f"[WARNING] last_hidden['groups'] is missing at t={float(timestep):.4f}")
        return

    groups_data = last_hidden["groups"]
    if not hasattr(pipeline, "_group_deltas"):
        pipeline._group_deltas = {g_idx: [] for g_idx in range(len(groups_info))}

    if not hasattr(pipeline, "_group_timesteps"):
        pipeline._group_timesteps = []

    pipeline._group_timesteps.append(float(timestep))
    
    out_channels = pipeline.transformer.config.in_channels // math.prod(patchifier.patch_size)

    for g_idx, (start_block, end_block) in enumerate(groups_info):
        group_dict = groups_data.get(g_idx, {})
        tokens_in = group_dict.get("in", None)
        tokens_out = group_dict.get("out", None)

        if tokens_in is None or tokens_out is None:
            continue
        
        tokens_in = tokens_in.to(dtype=torch.float32)
        tokens_out = tokens_out.to(dtype=torch.float32)

        if tokens_in.shape != tokens_out.shape:
            print(f"[ERROR] Shape mismatch in group {g_idx}: in={tokens_in.shape}, out={tokens_out.shape}")
            continue

        # Delta calculation
        delta_tokens = tokens_out - tokens_in  
        
        if delta_tokens.dim() == 3 and delta_tokens.shape[0] == 3:
            delta_cond = delta_tokens[1].unsqueeze(0)  # [1, N, D]
        else:
            delta_cond = delta_tokens  # fallback

        # Unpatchify
        unpatched_delta = patchifier.unpatchify(
            latents=delta_cond,
            output_height=latent_height,
            output_width=latent_width,
            out_channels=out_channels,
        )

        unpatched_delta = unpatched_delta.squeeze(0)
        pipeline._group_deltas[g_idx].append(unpatched_delta.to(dtype=torch.float32).cpu())

    last_hidden["groups"].clear()


def register_group_hooks(transformer: Transformer3DModel, group_size: int = 4):
    global last_hidden

    num_blocks = len(transformer.transformer_blocks)
    groups = []

    start = 0
    while start < num_blocks:
        end = min(start + group_size - 1, num_blocks - 1)
        groups.append((start, end))
        start += group_size

    last_hidden["groups"] = {}
    handles = []

    def make_hook(g_idx: int, kind: str):
        def hook(module, inputs, output):
            global last_hidden
            x = inputs[0] if kind == "in" else output

            if not isinstance(x, torch.Tensor):
                return

            x_cpu = x.detach().to("cpu", dtype=torch.bfloat16)

            if g_idx not in last_hidden["groups"]:
                last_hidden["groups"][g_idx] = {}

            last_hidden["groups"][g_idx][kind] = x_cpu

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
    return frame_tensor.unsqueeze(0).unsqueeze(2)


def calculate_padding(
    source_height: int, source_width: int, target_height: int, target_width: int
) -> tuple[int, int, int, int]:
    pad_height = target_height - source_height
    pad_width = target_width - source_width
    pad_top = pad_height // 2
    pad_bottom = pad_height - pad_top
    pad_left = pad_width // 2
    pad_right = pad_width - pad_left
    padding = (pad_left, pad_right, pad_top, pad_bottom)
    return padding


def convert_prompt_to_filename(text: str, max_len: int = 20) -> str:
    clean_text = "".join(
        char.lower() for char in text if char.isalpha() or char.isspace()
    )
    words = clean_text.split()
    result = []
    current_length = 0

    for word in words:
        new_length = current_length + len(word)
        if new_length <= max_len:
            result.append(word)
            current_length += len(word)
        else:
            break
    return "-".join(result)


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


def create_ltx_video_pipeline(
    ckpt_path: str,
    precision: str,
    text_encoder_model_name_or_path: str,
    sampler: Optional[str] = None,
    device: Optional[str] = None,
    enhance_prompt: bool = False,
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
    text_encoder.to(device)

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

    pipeline = LTXVideoPipeline(**submodel_dict)
    pipeline = pipeline.to(device)
    return pipeline


def create_latent_upsampler(latent_upsampler_model_path: str, device: str):
    latent_upsampler = LatentUpsampler.from_pretrained(latent_upsampler_model_path)
    latent_upsampler.to(device)
    latent_upsampler.eval()
    return latent_upsampler


# -------------------------------------------------------------------------
# Initialize Models Once
# -------------------------------------------------------------------------
def initialize_models(pipeline_config: str, device: str = None):
    if not os.path.isfile(pipeline_config):
        raise ValueError(f"Pipeline config file {pipeline_config} does not exist")
    
    with open(pipeline_config, "r") as f:
        pipeline_params = yaml.safe_load(f)

    # Hardcoded paths
    ltxv_model_path = "/home/gilio/LTX-Video-weights/ltxv-13b-0.9.7-distilled.safetensors"
    spatial_upscaler_model_path = "/home/gilio/LTX-Video-weights/ltxv-spatial-upscaler-0.9.7.safetensors"

    if not os.path.isfile(ltxv_model_path):
        raise FileNotFoundError(f"Model file not found at {ltxv_model_path}")
    if not os.path.isfile(spatial_upscaler_model_path):
        raise FileNotFoundError(f"Spatial upscaler file not found at {spatial_upscaler_model_path}")

    logger.warning(f"Using model: {ltxv_model_path}")
    logger.warning(f"Using spatial upscaler: {spatial_upscaler_model_path}")

    device = device or get_device()
    
    prompt_enhancement_words_threshold = pipeline_params.get("prompt_enhancement_words_threshold", 0)
    
    pipeline = create_ltx_video_pipeline(
        ckpt_path=ltxv_model_path,
        precision=pipeline_params["precision"],
        text_encoder_model_name_or_path=pipeline_params["text_encoder_model_name_or_path"],
        sampler=pipeline_params["sampler"],
        device=device,
        enhance_prompt=(prompt_enhancement_words_threshold > 0),
        prompt_enhancer_image_caption_model_name_or_path=pipeline_params["prompt_enhancer_image_caption_model_name_or_path"],
        prompt_enhancer_llm_model_name_or_path=pipeline_params["prompt_enhancer_llm_model_name_or_path"],
    )

    latent_upsampler = None
    if pipeline_params.get("pipeline_type", None) == "multi-scale":
        latent_upsampler = create_latent_upsampler(spatial_upscaler_model_path, pipeline.device)
        pipeline = LTXMultiScalePipeline(pipeline, inner_pipeline=pipeline, latent_upsampler=latent_upsampler)

    return pipeline, pipeline_params

# -------------------------------------------------------------------------
# infer
# -------------------------------------------------------------------------
def infer(
    pipeline, 
    pipeline_params, 
    output_path: Optional[str],
    seed: int,
    image_cond_noise_scale: float,
    height: Optional[int],
    width: Optional[int],
    num_frames: int,
    frame_rate: int,
    num_inference_steps: int,
    prompt: str,
    negative_prompt: str,
    offload_to_cpu: bool,
    input_media_path: Optional[str] = None,
    conditioning_media_paths: Optional[List[str]] = None,
    conditioning_strengths: Optional[List[float]] = None,
    conditioning_start_frames: Optional[List[int]] = None,
    device: Optional[str] = None,
    **kwargs, 
):
    
    if num_inference_steps is not None:
        pipeline_params["num_inference_steps"] = num_inference_steps

    if kwargs.get("input_image_path", None):
        logger.warning("Please use conditioning_media_paths instead of input_image_path.")
        assert not conditioning_media_paths and not conditioning_start_frames
        conditioning_media_paths = [kwargs["input_image_path"]]
        conditioning_start_frames = [0]

    # Validate conditioning arguments
    if conditioning_media_paths:
        if not conditioning_strengths:
            conditioning_strengths = [1.0] * len(conditioning_media_paths)
        if not conditioning_start_frames:
            raise ValueError("If `conditioning_media_paths` is provided, `conditioning_start_frames` must also be provided")
        if len(conditioning_media_paths) != len(conditioning_strengths) or len(conditioning_media_paths) != len(conditioning_start_frames):
            raise ValueError("`conditioning_media_paths`, `conditioning_strengths`, and `conditioning_start_frames` must have the same length")
        if any(s < 0 or s > 1 for s in conditioning_strengths):
            raise ValueError("All conditioning strengths must be between 0 and 1")
        if any(f < 0 or f >= num_frames for f in conditioning_start_frames):
            raise ValueError(f"All conditioning start frames must be between 0 and {num_frames-1}")

    seed_everething(seed)
    
    if offload_to_cpu and not torch.cuda.is_available():
        offload_to_cpu = False
    else:
        offload_to_cpu = offload_to_cpu and get_total_gpu_memory() < 30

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
    
    # Metadata handling
    metadata_json = kwargs.get("metadata", None)
    if metadata_json:
        metadata_to_save = metadata_json
    else:
        metadata_to_save = {
            "id": unique_name,
            "topic": kwargs.get("topic", ""),
            "labels_static": json.loads(kwargs.get("labels_static", "[]")),
            "labels_dynamic": json.loads(kwargs.get("labels_dynamic", "[]")),
        }
        
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata_to_save, f, indent=2)
    print(f"[INFO] Saved metadata to {output_dir/'metadata.json'}")

    # Dimensions
    height_padded = ((height - 1) // 32 + 1) * 32
    width_padded = ((width - 1) // 32 + 1) * 32
    num_frames_padded = ((num_frames - 2) // 8 + 1) * 8 + 1
    padding = calculate_padding(height, width, height_padded, width_padded)
    logger.warning(f"Padded dimensions: {height_padded}x{width_padded}x{num_frames_padded}")

    # Enhance Prompt Logic
    prompt_enhancement_words_threshold = pipeline_params.get("prompt_enhancement_words_threshold", 0)
    prompt_word_count = len(prompt.split())
    enhance_prompt = (prompt_enhancement_words_threshold > 0 and prompt_word_count < prompt_enhancement_words_threshold)

    # Hooks
    groups_info, group_hooks = register_group_hooks(pipeline.transformer, group_size=4)

    # Prepare Media
    media_item = None
    if input_media_path:
        media_item = load_media_file(input_media_path, height, width, num_frames_padded, padding)

    conditioning_items = (
        prepare_conditioning(
            conditioning_media_paths, conditioning_strengths, conditioning_start_frames,
            height, width, num_frames, padding, pipeline
        ) if conditioning_media_paths else None
    )

    stg_mode = pipeline_params.get("stg_mode", "attention_values")
    
    if stg_mode.lower() in ["stg_av", "attention_values"]:
        skip_layer_strategy = SkipLayerStrategy.AttentionValues
    elif stg_mode.lower() in ["stg_as", "attention_skip"]:
        skip_layer_strategy = SkipLayerStrategy.AttentionSkip
    elif stg_mode.lower() in ["stg_r", "residual"]:
        skip_layer_strategy = SkipLayerStrategy.Residual
    elif stg_mode.lower() in ["stg_t", "transformer_block"]:
        skip_layer_strategy = SkipLayerStrategy.TransformerBlock
    else:
        raise ValueError(f"Invalid spatiotemporal guidance mode: {stg_mode}")

    sample = {
        "prompt": prompt,
        "prompt_attention_mask": None,
        "negative_prompt": negative_prompt,
        "negative_prompt_attention_mask": None,
    }

    device = device or get_device()
    generator = torch.Generator(device=device).manual_seed(seed)
    
    # Inject attributes for callback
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
    pipeline._group_deltas = {g_idx: [] for g_idx in range(len(groups_info))}
    pipeline._group_timesteps = []
    
    if not hasattr(pipeline, "_patch_coords"):
        all_hw = [(h, w) for h in range(pipeline._latent_height) for w in range(pipeline._latent_width)]
        pipeline._patch_coords = random.sample(all_hw, 7)

    # Filter params for pipeline call
    run_params = pipeline_params.copy()
    keys_to_remove = ["precision", "text_encoder_model_name_or_path", "sampler", 
                      "prompt_enhancer_image_caption_model_name_or_path", 
                      "prompt_enhancer_llm_model_name_or_path", "stg_mode", 
                      "prompt_enhancement_words_threshold", "pipeline_type"]
    for k in keys_to_remove:
        run_params.pop(k, None)

    # -------------------------------------------------------------
    # CRITICAL FIX: Explicitly set num_inference_steps on the pipeline
    # so the callback can read it via getattr(pipeline, "num_inference_steps")
    # -------------------------------------------------------------
    pipeline.num_inference_steps = run_params.get("num_inference_steps", 8)

    images = pipeline(
        **run_params,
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
        mixed_precision=(pipeline_params["precision"] == "mixed_precision"),
        offload_to_cpu=offload_to_cpu,
        device=device,
        enhance_prompt=enhance_prompt,
        output_path=output_dir,
    ).images

    # Post-processing / Saving
    (pad_left, pad_right, pad_top, pad_bottom) = padding
    pad_bottom = -pad_bottom
    pad_right = -pad_right
    if pad_bottom == 0: pad_bottom = images.shape[3]
    if pad_right == 0: pad_right = images.shape[4]
    images = images[:, :, :num_frames, pad_top:pad_bottom, pad_left:pad_right]

    for i in range(images.shape[0]):
        video_np = images[i].permute(1, 2, 3, 0).cpu().float().numpy()
        video_np = (video_np * 255).astype(np.uint8)
        fps = frame_rate
        out_h, out_w = video_np.shape[1:3]
        
        if video_np.shape[0] == 1:
            output_filename = get_unique_filename(f"image_{i}", ".png", prompt, seed, (out_h, out_w, num_frames), output_dir)
            imageio.imwrite(output_filename, video_np[0])
        else:
            output_filename = get_unique_filename(f"video_{i}", ".mp4", prompt, seed, (out_h, out_w, num_frames), output_dir)
            with imageio.get_writer(output_filename, fps=fps) as video:
                for frame in video_np:
                    video.append_data(frame)
            logger.warning(f"Output saved to {output_filename}")

    # Save Deltas
    if hasattr(pipeline, "_group_deltas") and hasattr(pipeline, "_group_timesteps"):
        for g_idx, delta_list in pipeline._group_deltas.items():
            if not delta_list:
                continue
            deltas_tensor = torch.stack(delta_list)
            meta = {
                "timesteps": pipeline._group_timesteps,
                "prompt": prompt,
                "id": unique_name,
                "group_index": g_idx,
                "blocks": pipeline._groups[g_idx],
            }
            filename = output_dir / f"group{g_idx:02d}_deltas.pt"
            torch.save({"deltas": deltas_tensor, "meta": meta}, filename)
            print(f"[INFO] Saved group {g_idx} deltas to {filename}")

    # Remove Hooks
    for h in group_hooks:
        h.remove()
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
    conditioning_items = []
    for path, strength, start_frame in zip(
        conditioning_media_paths, conditioning_strengths, conditioning_start_frames
    ):
        num_input_frames = orig_num_input_frames = get_media_num_frames(path)
        if hasattr(pipeline, "trim_conditioning_sequence") and callable(getattr(pipeline, "trim_conditioning_sequence")):
            num_input_frames = pipeline.trim_conditioning_sequence(start_frame, orig_num_input_frames, num_frames)
        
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
    is_video = any(media_path.lower().endswith(ext) for ext in [".mp4", ".avi", ".mov", ".mkv"])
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
    is_video = any(media_path.lower().endswith(ext) for ext in [".mp4", ".avi", ".mov", ".mkv"])
    if is_video:
        reader = imageio.get_reader(media_path)
        num_input_frames = min(reader.count_frames(), max_frames)
        frames = []
        for i in range(num_input_frames):
            frame = Image.fromarray(reader.get_data(i))
            frame_tensor = load_image_to_tensor_with_resize_and_crop(frame, height, width, just_crop=just_crop)
            frame_tensor = torch.nn.functional.pad(frame_tensor, padding)
            frames.append(frame_tensor)
        reader.close()
        media_tensor = torch.cat(frames, dim=2)
    else:
        media_tensor = load_image_to_tensor_with_resize_and_crop(media_path, height, width, just_crop=just_crop)
        media_tensor = torch.nn.functional.pad(media_tensor, padding)
    return media_tensor


def main():
    parser = argparse.ArgumentParser(description="Load models ONCE and run batch inference from JSON.")

    # General Args
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--seed", type=int, default="171198")
    parser.add_argument("--num_images_per_prompt", type=int, default=1)
    parser.add_argument("--image_cond_noise_scale", type=float, default=0.15)
    
    # Batch Processing Args
    parser.add_argument("--json_file", type=str, help="Path to JSON file for batch processing", required=False)
    parser.add_argument("--start_id", type=int, default=0, help="Start ID for filtering")
    parser.add_argument("--end_id", type=int, default=100000, help="End ID for filtering")
    
    # Video Specs
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1216)
    parser.add_argument("--num_frames", type=int, default=121)
    parser.add_argument("--frame_rate", type=int, default=30)
    parser.add_argument("--num_inference_steps", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--pipeline_config", type=str, default="configs/ltxv-13b-0.9.7-distilled.yaml")

    # Single Run Args (if no JSON provided)
    parser.add_argument("--prompt", type=str, help="Text prompt")
    parser.add_argument("--negative_prompt", type=str, default="worst quality, inconsistent motion, blurry, jittery, distorted")
    parser.add_argument("--id", type=int, help="ID of the prompt")
    parser.add_argument("--offload_to_cpu", action="store_true")
    
    # Conditioning
    parser.add_argument("--input_media_path", type=str, default=None)
    parser.add_argument("--conditioning_media_paths", type=str, nargs="*")
    parser.add_argument("--conditioning_strengths", type=float, nargs="*")
    parser.add_argument("--conditioning_start_frames", type=int, nargs="*")

    # Extra Metadata placeholders
    parser.add_argument("--topic", type=str, default="")
    parser.add_argument("--labels_static", type=str, default="[]")
    parser.add_argument("--labels_dynamic", type=str, default="[]")

    args = parser.parse_args()
    logger.warning(f"Initializing arguments: {args}")

    # 1. Load Models ONCE
    pipeline, pipeline_params = initialize_models(args.pipeline_config, args.device)
    logger.info("Models loaded successfully.")

    # 2. Check execution mode (Batch vs Single)
    if args.json_file:
        logger.info(f"Batch mode: Loading {args.json_file} and filtering IDs {args.start_id} to {args.end_id}")
        with open(args.json_file, 'r') as f:
            data = json.load(f)
        
        count = 0
        for item in data:
            item_id = item.get("id")
            if args.start_id <= item_id <= args.end_id:
                count += 1
                print(f"\n[BATCH] Processing ID: {item_id} | Prompt: {item.get('prompt')}")
                
                # Copy global args and update with item specific data
                run_args = vars(args).copy()
                run_args.update({
                    "prompt": item.get("prompt"),
                    "seed": item.get("seed", args.seed),
                    "id": item_id,
                    "metadata": item.get("metadata", None)
                })

                # Call infer with the pre-loaded pipeline
                infer(pipeline=pipeline, pipeline_params=pipeline_params, **run_args)
        
        print(f"\n[BATCH] Finished processing {count} items.")
    
    else:
        # Single run mode
        logger.info("Single run mode.")
        if not args.prompt:
            logger.error("No prompt provided and no JSON file specified.")
            return
        
        infer(pipeline=pipeline, pipeline_params=pipeline_params, **vars(args))


if __name__ == "__main__":
    print("Starting inference script...")  
    main()