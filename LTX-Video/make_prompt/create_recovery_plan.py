import os
import json
from collections import Counter

# ==========================================
# הגדרות
# ==========================================
VIDEO_DIR = "/mnt/new_groups/azencot_group/LTX-video/video/"
BASE_DIR = "/home/gilio/LTX-Video/make_prompt"
PAIRS_DIR = os.path.join(BASE_DIR, "pairs")
MASTER_FILE = os.path.join(BASE_DIR, "master_index.json")

OUTPUT_QUEUE_FILE = "/home/gilio/LTX-Video/make_prompt/recovery_queues_final.json"

TARGET_PAIRS = 120

ALLOWED_CONCEPTS = {"gender", "age", "profession", "time", "camera", "speed", "style", "color"}

def create_recovery_plan_v3():
    print(f"Scanning storage at: {VIDEO_DIR} ...")
    
    # 1. מיפוי קיים
    existing_ids = set()
    if os.path.exists(VIDEO_DIR):
        for item in os.listdir(VIDEO_DIR):
            full_path = os.path.join(VIDEO_DIR, item)
            if os.path.isdir(full_path) and item.isdigit():
                existing_ids.add(int(item))
    
    print(f"Found {len(existing_ids)} existing folders.")

    # 2. טעינת Master Index
    print("Loading Master Index...")
    if not os.path.exists(MASTER_FILE):
        print(f"Error: Master file not found at {MASTER_FILE}")
        return

    with open(MASTER_FILE, 'r') as f:
        master_list = json.load(f)
    master_dict = {item['id']: item for item in master_list}

    # 3. חישוב חוסרים (רק לקונספטים המותרים)
    recovery_ids = set()
    
    if not os.path.exists(PAIRS_DIR):
        print(f"Error: Pairs directory not found at {PAIRS_DIR}")
        return

    pair_files = sorted([f for f in os.listdir(PAIRS_DIR) if f.startswith("pairs_") and f.endswith(".json")])
    
    print("-" * 60)
    print(f"{'Concept':<15} | {'Existing':<10} | {'Status'}")
    print("-" * 60)

    for p_file in pair_files:
        concept = p_file.replace("pairs_", "").replace(".json", "")
        
        # --- סינון כאן ---
        # אם הקונספט לא ברשימה המותרת, מדלגים עליו מיד
        if concept not in ALLOWED_CONCEPTS:
            continue

        with open(os.path.join(PAIRS_DIR, p_file), 'r') as f:
            planned_pairs = json.load(f)

        valid_count = 0
        orphans = []       
        missing_both = []  
        
        for pair in planned_pairs:
            src = pair['id_source']
            tgt = pair['id_target']
            
            src_exists = src in existing_ids
            tgt_exists = tgt in existing_ids
            
            if src_exists and tgt_exists:
                valid_count += 1
            elif src_exists and not tgt_exists:
                orphans.append(tgt)
            elif not src_exists and tgt_exists:
                orphans.append(src)
            else:
                missing_both.append((src, tgt))

        if valid_count >= TARGET_PAIRS:
            print(f"{concept:<15} | {valid_count:<10} | OK (Target met)")
            continue
        
        needed = TARGET_PAIRS - valid_count
        print(f"{concept:<15} | {valid_count:<10} | MISSING {needed} -> Adding to queue")
        
        # אסטרטגיה: קודם יתומים, אחר כך חדשים
        for missing_id in orphans:
            if needed <= 0: break
            if missing_id not in existing_ids:
                recovery_ids.add(missing_id)
                needed -= 1
        
        if needed > 0:
            for src, tgt in missing_both:
                if needed <= 0: break
                recovery_ids.add(src)
                recovery_ids.add(tgt)
                needed -= 1

    # 4. הכנת הנתונים לשמירה
    queue_data = []
    for rid in recovery_ids:
        if rid in master_dict:
            queue_data.append(master_dict[rid])
        else:
            print(f"Warning: ID {rid} missing from Master Index!")

    # שמירה לקובץ
    with open(OUTPUT_QUEUE_FILE, 'w', encoding='utf-8') as f:
        json.dump(queue_data, f, indent=2, ensure_ascii=False)

    # ==========================================
    # 5. דוח סיכום
    # ==========================================
    print("\n" + "="*30)
    print("FINAL QUEUE BREAKDOWN (V3)")
    print("="*30)
    
    stats = Counter()
    for item in queue_data:
        # בדיקה לאיזה קונספט שייך ה-ID
        c_name = item.get('metadata', {}).get('concept', 'Unknown')
        stats[c_name] += 1
        
    for concept_name, count in stats.most_common():
        print(f"  • {concept_name:<15}: {count} videos")
        
    print("-" * 30)
    print(f"  TOTAL TO GENERATE: {len(queue_data)}")
    print("="*30)
    print(f"File saved to: {os.path.abspath(OUTPUT_QUEUE_FILE)}")

if __name__ == "__main__":
    create_recovery_plan_v3()