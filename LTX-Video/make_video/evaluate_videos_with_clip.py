#!/usr/bin/env python
import os
import json
import argparse
from glob import glob

import torch
import numpy as np
import pandas as pd
import imageio.v2 as imageio
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm

from transformers import (
    CLIPProcessor,
    CLIPModel,
    AutoProcessor,
    AutoModel,
)

# ------------------------------------------------------------
# Utils
# ------------------------------------------------------------

VIDEO_EXTS = [".mp4", ".webm", ".gif", ".avi", ".mov"]


def find_video_file(video_dir):
    """מוצא קובץ וידאו בתיקייה של id מסוים."""
    if not os.path.isdir(video_dir):
        return None

    # קודם כל קבצים שמתחילים ב־video_output
    candidates = []
    for ext in VIDEO_EXTS:
        candidates.extend(glob(os.path.join(video_dir, f"video_output*{ext}")))

    # אם לא מצאנו – נחפש כל קובץ עם אחת הסיומות
    if not candidates:
        for ext in VIDEO_EXTS:
            candidates.extend(glob(os.path.join(video_dir, f"*{ext}")))

    if not candidates:
        return None

    # אם יש כמה – ניקח את הראשון בסדר לקסיקוגרפי
    return sorted(candidates)[0]


def read_first_frame(video_path):
    """מחזיר פריים ראשון כ־PIL.Image עבור CLIP-Image."""
    reader = imageio.get_reader(video_path)
    frame = reader.get_data(0)
    reader.close()
    return Image.fromarray(frame)


def sample_video_frames(video_path, num_frames=8):
    """
    דוגם num_frames פריימים מהווידאו באופן שווה בזמן.
    מחזיר רשימה של np.ndarray בגודל (H, W, 3) – מה ש-X-CLIP מצפה לקבל.
    """
    reader = imageio.get_reader(video_path)
    n_frames = reader.count_frames()
    if n_frames == 0:
        reader.close()
        return []

    idxs = np.linspace(0, n_frames - 1, num_frames, dtype=int)
    frames = []
    for i in idxs:
        frame = reader.get_data(i)  # numpy array (H, W, 3)
        frames.append(frame)
    reader.close()
    return frames


# ------------------------------------------------------------
# CLIP image score
# ------------------------------------------------------------

def compute_imagestart_score(clip_model, clip_processor, prompt, frame, device):
    """
    CLIP Text-Image similarity לפריים הראשון.
    מחזיר scalar float.
    """
    inputs = clip_processor(
        text=[prompt],
        images=[frame],
        return_tensors="pt",
        padding=True
    ).to(device)

    with torch.no_grad():
        outputs = clip_model(**inputs)
        # logits_per_image: [batch_img, batch_text]
        logits = outputs.logits_per_image  # shape [1, 1]
        score = logits[0, 0].item()

    return float(score)


# ------------------------------------------------------------
# X-CLIP video score
# ------------------------------------------------------------

def compute_xclip_score(xclip_model, xclip_processor, prompt, frames, device):
    """
    מחשב similarity טקסט–וידאו עם X-CLIP.
    frames – רשימת np.ndarray (H, W, 3).
    """
    if len(frames) == 0:
        return None

    # processor מטפל גם בטקסט וגם בוידאו ומכין הכל למודל
    inputs = xclip_processor(
        text=[prompt],
        videos=frames,
        return_tensors="pt",
        padding=True,
    ).to(device)

    with torch.no_grad():
        outputs = xclip_model(**inputs)
        # similarity וידאו-טקסט
        logits_per_video = outputs.logits_per_video  # shape [video_batch, text_batch]
        score = logits_per_video[0, 0].item()

    return float(score)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--json_path",
        type=str,
        required=True,
        help="קובץ ה-JSON עם השדות id ו-scene",
    )
    parser.add_argument(
        "--videos_root",
        type=str,
        required=True,
        help="תיקיית הבסיס של הווידאוים, למשל /groups/azencot_group/LTX-video/video/",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="clip_xclip_scores.csv",
        help="שם קובץ ה-CSV ליצוא התוצאות",
    )
    parser.add_argument(
        "--num_frames_xclip",
        type=int,
        default=8,
        help="כמה פריימים לדגום לכל וידאו עבור X-CLIP",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # ---- טענת המודלים ----
    print("Loading CLIP image model...")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    print("Loading X-CLIP video model...")
    xclip_model_name = "microsoft/xclip-base-patch32"
    xclip_processor = AutoProcessor.from_pretrained(xclip_model_name)
    xclip_model = AutoModel.from_pretrained(xclip_model_name).to(device)

    # ---- קריאת ה-JSON ----
    print(f"Loading JSON from {args.json_path}")
    with open(args.json_path, "r") as f:
        data = json.load(f)

    # מצפים לרשימת אובייקטים, כל אחד עם id ו-scene
    results = []

    for item in tqdm(data, desc="Processing videos"):
        vid_id = item["id"]
        prompt = item["scene"]

        video_dir = os.path.join(args.videos_root, str(vid_id))
        video_path = find_video_file(video_dir)

        if video_path is None:
            print(f"[WARN] No video found for id={vid_id} in {video_dir}")
            results.append({
                "id": vid_id,
                "prompt": prompt,
                "video_path": None,
                "ImageStartScore": None,
                "XClipScore": None,
            })
            continue

        # ----- ImageStartScore -----
        try:
            first_frame = read_first_frame(video_path)
            image_score = compute_imagestart_score(
                clip_model, clip_processor, prompt, first_frame, device
            )
        except Exception as e:
            print(f"[ERROR] CLIP image score failed for id={vid_id}: {e}")
            image_score = None

        # ----- X-CLIP video score -----
        try:
            frames = sample_video_frames(
                video_path, num_frames=args.num_frames_xclip
            )
            xclip_score = compute_xclip_score(
                xclip_model,
                xclip_processor,
                prompt,
                frames,
                device,
            )
        except Exception as e:
            print(f"[ERROR] X-CLIP score failed for id={vid_id}: {e}")
            xclip_score = None

        results.append({
            "id": vid_id,
            "prompt": prompt,
            "video_path": video_path,
            "ImageStartScore": image_score,
            "XClipScore": xclip_score,
        })

    # ---- שמירת CSV ----
    df = pd.DataFrame(results)
    df.to_csv(args.output_csv, index=False)
    print(f"Saved scores to {args.output_csv}")

    # ---- ויזואליזציה ----
    # נסנן רשומות בלי ציון
    valid_img = df["ImageStartScore"].dropna()
    valid_xclip = df["XClipScore"].dropna()

    if len(valid_img) > 0:
        plt.figure()
        plt.hist(valid_img, bins=40)
        plt.xlabel("ImageStartScore (CLIP)")
        plt.ylabel("Count")
        plt.title("Distribution of ImageStartScore")
        plt.tight_layout()
        plt.savefig("hist_imagestartscore.png")
        plt.close()
        print("Saved hist_imagestartscore.png")

    if len(valid_xclip) > 0:
        plt.figure()
        plt.hist(valid_xclip, bins=40)
        plt.xlabel("XClipScore (Video-Text)")
        plt.ylabel("Count")
        plt.title("Distribution of XClipScore")
        plt.tight_layout()
        plt.savefig("hist_xclipscore.png")
        plt.close()
        print("Saved hist_xclipscore.png")

    # scatter משותף
    if len(valid_img) > 0 and len(valid_xclip) > 0:
        df_valid = df.dropna(subset=["ImageStartScore", "XClipScore"])
        plt.figure()
        plt.scatter(df_valid["ImageStartScore"], df_valid["XClipScore"], alpha=0.5)
        plt.xlabel("ImageStartScore (CLIP)")
        plt.ylabel("XClipScore (Video-Text)")
        plt.title("Image vs Video scores")
        plt.tight_layout()
        plt.savefig("scatter_image_vs_xclip.png")
        plt.close()
        print("Saved scatter_image_vs_xclip.png")


if __name__ == "__main__":
    main()
