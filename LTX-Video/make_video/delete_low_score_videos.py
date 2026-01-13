#!/usr/bin/env python3
import argparse
import csv
import json
import os
import shutil

def parse_args():
    parser = argparse.ArgumentParser(description="Delete low-score videos and JSON entries.")
    parser.add_argument("--csv_path", required=True, help="נתיב לקובץ ה-CSV עם הציונים")
    parser.add_argument("--json_path", required=True, help="נתיב לקובץ ה-JSON עם הסצנות (labels_static/labels_dynamic/id/...)")
    parser.add_argument("--video_root", required=True, help="התיקייה שבה כל התיקיות של ה-id (למשל /groups/azencot_group/LTX-video/video/)")
    return parser.parse_args()

def collect_bad_ids(csv_path):
    bad_ids = set()
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                img_score = float(row["ImageStartScore"])
                xclip_score = float(row["XClipScore"])
                vid_id = int(row["id"])
            except (KeyError, ValueError) as e:
                print(f"[WARN] Skip row because of error: {e} | row={row}")
                continue

            # התנאי שלך:
            if (xclip_score < 20) and (img_score < 24):
                bad_ids.add(vid_id)

    sorted_ids = sorted(bad_ids)
    print(f"[INFO] Found {len(sorted_ids)} ids to delete:")
    print(sorted_ids)
    return sorted_ids

def clean_json(json_path, bad_ids):
    # גיבוי ליתר ביטחון
    backup_path = json_path + ".bak"
    if not os.path.exists(backup_path):
        shutil.copy2(json_path, backup_path)
        print(f"[INFO] Backup JSON created at: {backup_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    before = len(data)
    bad_set = set(bad_ids)
    data_clean = [item for item in data if int(item.get("id", -1)) not in bad_set]
    after = len(data_clean)

    removed = before - after
    print(f"[INFO] Removed {removed} entries from JSON (from {before} to {after}).")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data_clean, f, ensure_ascii=False, indent=2)
    print(f"[INFO] JSON updated: {json_path}")

def delete_video_folders(video_root, bad_ids):
    for vid_id in bad_ids:
        folder = os.path.join(video_root, str(vid_id))
        if os.path.isdir(folder):
            print(f"[INFO] Deleting folder: {folder}")
            shutil.rmtree(folder)
        else:
            print(f"[WARN] Folder not found (skip): {folder}")

def write_deleted_ids_log(csv_path, bad_ids):
    # שומר קובץ deleted_ids.txt באותה תיקייה של ה-CSV
    dir_name = os.path.dirname(csv_path)
    log_path = os.path.join(dir_name, "deleted_ids.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        for vid_id in bad_ids:
            f.write(f"{vid_id}\n")
    print(f"[INFO] Written deleted id list to: {log_path}")

def main():
    args = parse_args()
    bad_ids = collect_bad_ids(args.csv_path)

    if not bad_ids:
        print("[INFO] No ids to delete. Exiting.")
        return

    clean_json(args.json_path, bad_ids)
    delete_video_folders(args.video_root, bad_ids)
    write_deleted_ids_log(args.csv_path, bad_ids)

    print("[DONE] Cleanup finished.")

if __name__ == "__main__":
    main()
