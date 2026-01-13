# make_flickr30k_embeds.py
# שימוש: python make_flickr30k_embeds.py
# יוצא תיקייה: ./flickr30k_clip_l14/

from datasets import load_dataset
import torch, numpy as np, pandas as pd
from pathlib import Path
from tqdm import tqdm
import pyarrow as pa, pyarrow.parquet as pq
import open_clip

OUT_DIR = Path("flickr30k_clip_l14")
BATCH = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "hf-hub:laion/CLIP-ViT-L-14-laion2B-s32B-b82K"  # 768-dim

def main():
    print("[i] Loading Flickr30k (parquet revision)…")
    ds = load_dataset("nlphuji/flickr30k", revision="refs/convert/parquet", split="test")
    n = len(ds)
    print(f"[i] Dataset rows: {n} (columns: {list(ds.features.keys())})")

    print("[i] Loading OpenCLIP model & preprocess…")
    # חלק מהגרסאות מחזירות (model, preprocess) / אחרות (model, preprocess, tokenizer)
    ret = open_clip.create_model_from_pretrained(MODEL_ID)
    if len(ret) == 2:
        model, preprocess = ret
    else:
        model, preprocess, _ = ret
    model = model.eval().to(DEVICE)

    # DataLoader פשוט על גבי HF dataset
    class HFImgDataset(torch.utils.data.Dataset):
        def __init__(self, hf_ds): self.hf_ds = hf_ds
        def __len__(self): return len(self.hf_ds)
        def __getitem__(self, i):
            ex = self.hf_ds[i]
            return preprocess(ex["image"]), ex["filename"], ex.get("img_id", i), ex.get("split", "train")

    dl = torch.utils.data.DataLoader(
        HFImgDataset(ds), batch_size=BATCH, num_workers=4, pin_memory=True, shuffle=False
    )

    print("[i] Encoding images → CLIP ViT-L/14 (L2-normalized)…")
    all_embs, filenames, img_ids, splits = [], [], [], []
    with torch.no_grad():
        for imgs, fns, iids, sps in tqdm(dl, desc="Encoding images", total=len(dl)):
            imgs = imgs.to(DEVICE)
            feats = model.encode_image(imgs).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_embs.append(feats.cpu())
            filenames += list(fns)
            img_ids   += list(iids)
            splits    += list(sps)

    X = torch.cat(all_embs, dim=0).numpy()  # [N, 768]
    assert X.shape[0] == n, "mismatch N"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # שמירת אמבדינגים לתמונות (float16 לחיסכון; אפשר לטעון ולהמיר ל-fp32 ב-SAE)
    img_npy = OUT_DIR / "flickr30k_img_emb_clip_l14.f16.npy"
    np.save(img_npy, X.astype(np.float16))
    print(f"[✓] Saved image embeddings: {img_npy}  shape={X.shape}, dtype=float16")

    # Parquet עם אמבדינגים כ-list + מטא
    emb_table = pa.table({
        "filename": pa.array(filenames),
        "img_id": pa.array(img_ids),
        "split": pa.array(splits),
        "img_emb": pa.array([row.astype(np.float32).tolist() for row in X], type=pa.list_(pa.float32())),
    })
    emb_parquet = OUT_DIR / "flickr30k_img_emb_clip_l14.parquet"
    pq.write_table(emb_table, emb_parquet, compression="zstd")
    print(f"[✓] Saved embeddings+meta parquet: {emb_parquet}")

    # כתובים (flatten 5 לכל תמונה) → גם CSV וגם Parquet
    print("[i] Flatten captions…")
    cap_rows = []
    for ex in tqdm(ds, total=n, desc="Captions"):
        f = ex["filename"]; ids = ex["sentids"]; caps = ex["caption"]
        for j, (sid, cap) in enumerate(zip(ids, caps)):
            cap_rows.append({"filename": f, "cap_idx": int(j), "sent_id": str(sid), "caption": cap})

    caps_df = pd.DataFrame(cap_rows, columns=["filename", "cap_idx", "sent_id", "caption"])
    caps_csv = OUT_DIR / "flickr30k_captions.csv"
    caps_parquet = OUT_DIR / "flickr30k_captions.parquet"
    caps_df.to_csv(caps_csv, index=False, encoding="utf-8")
    pq.write_table(pa.Table.from_pandas(caps_df), caps_parquet, compression="zstd")
    print(f"[✓] Saved captions: {caps_csv}  (+ {caps_parquet})  rows={len(caps_df)}")

    # מיפוי בסיסי: כל כתוב הוא זוג (filename, cap_idx) ששייך לתמונה
    pairs_csv = OUT_DIR / "flickr30k_pairs.csv"
    caps_df[["filename", "cap_idx"]].to_csv(pairs_csv, index=False)
    print(f"[✓] Saved pairs (mapping): {pairs_csv}")

    print("\n[✔] All done.")
    print(f"    SAE input: {img_npy}  # load, then .astype(np.float32) אם צריך fp32")
    print(f"    Texts:     {caps_csv} (כולל התאמה filename+cap_idx)")

if __name__ == "__main__":
    main()
