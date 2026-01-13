import os
import json

# ==========================================
# 1. הגדרות נתיבים
# ==========================================

VIDEO_DIR = "/mnt/new_groups/azencot_group/LTX-video/video/"

METADATA_DIR = "/home/gilio/LTX-Video/make_prompt" 
PAIRS_DIR = os.path.join(METADATA_DIR, "pairs")

CLEAN_OUTPUT_DIR = os.path.join(METADATA_DIR, "clean_pairs")

def verify_deltas_in_folder(folder_path):
    """
    בודק האם קיימים כל 12 קבצי ה-Deltas בתיקייה (00 עד 11).
    """
    # לפי התמונה יש 12 קבוצות (00 עד 11)
    # אם יש מספר אחר של בלוקים במודל, יש לשנות את המספר 12 כאן
    num_groups = 12 
    
    for i in range(num_groups):
        filename = f"group{i:02d}_deltas.pt"
        file_path = os.path.join(folder_path, filename)
        
        # אם אפילו קובץ אחד חסר - התיקייה לא תקינה
        if not os.path.exists(file_path):
            return False
            
    return True

def filter_and_export_pairs():
    print(f"Scanning directory: {VIDEO_DIR} ...")
    
    if not os.path.exists(VIDEO_DIR):
        print(f"Error: Video directory not found: {VIDEO_DIR}")
        return

    existing_ids = set()
    items = os.listdir(VIDEO_DIR)
    
    print("Checking folders and validation delta files...")
    
    for item in items:
        full_path = os.path.join(VIDEO_DIR, item)
        
        # 1. בדיקה שזו תיקייה ושהשם הוא מספר
        if os.path.isdir(full_path) and item.isdigit():
            
            # 2. בדיקה שהקבצים בפנים קיימים (groupXX_deltas.pt)
            if verify_deltas_in_folder(full_path):
                existing_ids.add(int(item))
            
    print(f"Found {len(existing_ids)} valid ID folders (containing all delta files).")
    
    if not os.path.exists(CLEAN_OUTPUT_DIR):
        os.makedirs(CLEAN_OUTPUT_DIR)
        print(f"Created output directory: {CLEAN_OUTPUT_DIR}")

    print("-" * 50)
    
    pair_files = sorted([f for f in os.listdir(PAIRS_DIR) if f.startswith("pairs_") and f.endswith(".json")])
    
    total_valid_pairs = 0
    
    for p_file in pair_files:
        concept = p_file.replace("pairs_", "").replace(".json", "")
        
        with open(os.path.join(PAIRS_DIR, p_file), 'r') as f:
            planned_pairs = json.load(f)
            
        valid_pairs_tuples = []
        
        for pair in planned_pairs:
            src = pair['id_source']
            tgt = pair['id_target']
            
            # בדיקה האם שני הצדדים קיימים ברשימה המאומתת
            if src in existing_ids and tgt in existing_ids:
                valid_pairs_tuples.append([src, tgt])
        
        if valid_pairs_tuples:
            output_filename = f"clean_pairs_{concept}.json"
            output_path = os.path.join(CLEAN_OUTPUT_DIR, output_filename)
            
            with open(output_path, 'w') as f:
                json.dump(valid_pairs_tuples, f, indent=2)
                
            print(f"Saved: {concept:<15} | Count: {len(valid_pairs_tuples)} pairs -> {output_filename}")
            total_valid_pairs += len(valid_pairs_tuples)
        else:
            print(f"Skipping: {concept:<15} | No valid pairs found on disk.")

    print("-" * 50)
    print(f"Total pairs ready for training: {total_valid_pairs}")
    print(f"Clean files are located in: {CLEAN_OUTPUT_DIR}")

if __name__ == "__main__":
    filter_and_export_pairs()