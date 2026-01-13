import random
import json
import os
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter

# ==========================================
# 1. Configuration & Constants
# ==========================================

OUTPUT_DIR = "/home/gilio/LTX-Video/make_prompt"
MASTER_FILE = "master_index.json"
PAIRS_DIR = "pairs"

NUM_CLUSTERS = 600  # Target ~10,000 videos

ACTIONS = [
    "drinking water", "eating", "playing guitar", "playing piano", 
    "painting", "running", "walking", 
    "cooking", "petting an animal", "dancing", "writing in a notebook"
]

# Definition of all possible concepts for the flat metadata structure
ALL_CONCEPTS_KEYS = [
    "time", "location", "camera", "speed", "style", "color", 
    "gender", "age", "profession"
]

CONCEPTS = {
    "time": { "options": ["in the morning", "at night"], "type": "triangular" },
    "location": { "options": ["in a bustling city", "in a public park"], "type": "triangular" },
    "camera": { "options": ["zoom in", "zoom out"], "type": "triangular" },
    "speed": { "options": ["slow motion", "hyper-lapse speed"], "type": "triangular" },
    "style": { "options": ["cartoon style"], "type": "binary" },
    "color": { "options": ["red", "blue"], "type": "triangular_color" }
}

SUBJECT_VARIANTS = {
    "gender": [("man", "woman"), ("boy", "girl")],
    "age": [("child", "adult"), ("adult", "elderly person")],
    "profession": [("person", "firefighter"), ("person", "police officer")]
}

# ==========================================
# 2. Helper Functions for Metadata
# ==========================================

def create_full_metadata(base_info, overrides=None):
    """
    Creates a metadata dictionary that ALWAYS has all concept keys.
    'base_info' contains: type, action, subject
    'overrides' contains specific concept values for this entry (e.g., time='at night')
    """
    # 1. Start with defaults (everything is 'none')
    meta = {key: "none" for key in ALL_CONCEPTS_KEYS}
    
    # 2. Add base info
    meta.update(base_info)
    
    # 3. Apply specific overrides if they exist
    if overrides:
        meta.update(overrides)
        
    # 4. Ensure logical consistency for subject-related fields
    # If the subject is 'person', then gender/age/profession are 'none' (or generic).
    # If the subject is 'man', strictly speaking gender='man'.
    # We map the 'subject' string to the relevant category field if applicable.
    
    subj = meta.get("subject", "person")
    
    # Simple heuristic to fill specific fields based on subject if not already set
    # (This ensures that if we are in a 'gender' swap, the 'gender' field reflects the subject)
    if overrides and "gender" in overrides:
        pass # Already set by the loop
    elif subj in ["man", "boy"]:
        meta["gender"] = subj # or 'male'
    elif subj in ["woman", "girl"]:
        meta["gender"] = subj # or 'female'
        
    if overrides and "age" in overrides:
        pass
    elif subj in ["child", "boy", "girl"]:
        meta["age"] = "child" # approximate
    elif subj in ["elderly person"]:
        meta["age"] = "elderly"
        
    if overrides and "profession" in overrides:
        pass
    elif subj in ["firefighter", "police officer", "doctor", "chef"]:
        meta["profession"] = subj
        
    return meta

# ==========================================
# 3. Data Management
# ==========================================

class DatasetManager:
    def __init__(self):
        self.master_data = []
        all_keys = list(CONCEPTS.keys()) + list(SUBJECT_VARIANTS.keys())
        self.pairs_data = {k: [] for k in all_keys}
        self.current_id = 10000

    def add_entry(self, prompt, seed, metadata):
        entry = {
            "id": self.current_id,
            "seed": seed,
            "prompt": prompt,
            "metadata": metadata
        }
        self.master_data.append(entry)
        self.current_id += 1
        return entry

    def add_pair(self, concept, id_a, id_b, comparison_type, diff):
        self.pairs_data[concept].append({
            "id_source": id_a,
            "id_target": id_b,
            "comparison_type": comparison_type, 
            "diff": diff
        })

# ==========================================
# 4. Generation Logic
# ==========================================

def clean_parts(parts):
    return ", ".join([p for p in parts if p and p != "none"])

def generate_dataset():
    manager = DatasetManager()
    print(f"Generating dataset with full metadata ({NUM_CLUSTERS} clusters)...")
    
    for _ in range(NUM_CLUSTERS):
        seed = random.randint(100000, 999999)
        base_action = random.choice(ACTIONS)
        base_subject = "person" 
        
        # --- 1. Base Entry ---
        base_prompt_str = clean_parts([f"A {base_subject} {base_action}"])
        
        # Create metadata with all fields
        base_meta = create_full_metadata(
            base_info={"type": "base", "action": base_action, "subject": base_subject}
        )
        
        base_entry = manager.add_entry(base_prompt_str, seed, base_meta)
        
        # --- 2. Modifiers (Time, Location, etc.) ---
        for concept_name, config in CONCEPTS.items():
            if concept_name == "color": continue 
            
            options = config["options"]
            option_entries = {}
            
            for opt in options:
                parts = [f"A {base_subject} {base_action}", opt]
                prompt = clean_parts(parts)
                
                # Metadata: Inherit base, overwrite the specific concept
                meta = create_full_metadata(
                    base_info={"type": "variation", "action": base_action, "subject": base_subject, 
                               "concept": concept_name, "variant": opt}, # Keep these for reference
                    overrides={concept_name: opt} # This fills the specific key (e.g., 'time': 'at night')
                )
                
                entry = manager.add_entry(prompt, seed, meta)
                option_entries[opt] = entry
                
                manager.add_pair(concept_name, base_entry["id"], entry["id"], "presence_absence", f"+{opt}")

            if config["type"] == "triangular" and len(options) >= 2:
                manager.add_pair(
                    concept_name, option_entries[options[0]]["id"], option_entries[options[1]]["id"],
                    "concept_swap", f"{options[0]}_to_{options[1]}"
                )

        # --- 3. Color ---
        obj = "shirt"
        # Base Color (Wearing shirt, no color specified)
        color_base_prompt = clean_parts([f"A {base_subject} {base_action}", f"wearing a {obj}"])
        
        color_base_meta = create_full_metadata(
            base_info={"type": "color_base", "action": base_action, "subject": base_subject, "object": obj}
        )
        
        color_base_entry = manager.add_entry(color_base_prompt, seed, color_base_meta)
        
        colors = CONCEPTS["color"]["options"]
        color_entries = {}
        for col in colors:
            parts = [f"A {base_subject} {base_action}", f"wearing a {col} {obj}"]
            prompt = clean_parts(parts)
            
            meta = create_full_metadata(
                base_info={"type": "variation", "action": base_action, "subject": base_subject, 
                           "concept": "color", "variant": col, "object": obj},
                overrides={"color": col}
            )
            
            entry = manager.add_entry(prompt, seed, meta)
            color_entries[col] = entry
            manager.add_pair("color", color_base_entry["id"], entry["id"], "presence_absence", f"+{col}")
            
        manager.add_pair("color", color_entries[colors[0]]["id"], color_entries[colors[1]]["id"], "concept_swap", f"{colors[0]}_to_{colors[1]}")

        # --- 4. Subject Swaps ---
        chosen_swap_type = random.choice(list(SUBJECT_VARIANTS.keys()))
        pairs_list = SUBJECT_VARIANTS[chosen_swap_type]
        
        pair_tuple = random.choice(pairs_list)
        subj_a, subj_b = pair_tuple
        
        # Entry A
        meta_a = create_full_metadata(
            base_info={"type": "swap_node", "action": base_action, "subject": subj_a, 
                       "concept": chosen_swap_type, "variant": subj_a},
            overrides={chosen_swap_type: subj_a} # e.g., 'gender': 'man'
        )
        entry_a = manager.add_entry(clean_parts([f"A {subj_a} {base_action}"]), seed, meta_a)
        
        # Entry B
        meta_b = create_full_metadata(
            base_info={"type": "swap_node", "action": base_action, "subject": subj_b, 
                       "concept": chosen_swap_type, "variant": subj_b},
            overrides={chosen_swap_type: subj_b} # e.g., 'gender': 'woman'
        )
        entry_b = manager.add_entry(clean_parts([f"A {subj_b} {base_action}"]), seed, meta_b)
        
        manager.add_pair(chosen_swap_type, entry_a["id"], entry_b["id"], "subject_swap", f"{subj_a}_to_{subj_b}")

    return manager

# ==========================================
# 5. Execution & Viz (Kept same logic)
# ==========================================

def run_sanity_checks(manager, output_dir):
    # Just running the overview chart code again for completeness
    print("Creating charts...")
    concept_stats = {}
    for concept, pairs in manager.pairs_data.items():
        if not pairs: continue
        concept_stats[concept] = Counter([p['comparison_type'] for p in pairs])

    base_actions = [m['metadata']['action'] for m in manager.master_data if m['metadata'].get('type') == 'base']
    action_counts = Counter(base_actions)

    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    plt.subplots_adjust(hspace=0.4)
    
    # Plot 1
    ax1 = axes[0]
    concepts = list(concept_stats.keys())
    type_presence = [concept_stats[c].get('presence_absence', 0) for c in concepts]
    type_swap = [concept_stats[c].get('concept_swap', 0) + concept_stats[c].get('subject_swap', 0) for c in concepts]
    indices = np.arange(len(concepts))
    ax1.bar(indices, type_presence, 0.6, label='Presence/Absence', color='#66b3ff', edgecolor='black')
    ax1.bar(indices, type_swap, 0.6, bottom=type_presence, label='Swap', color='#ff9999', edgecolor='black')
    ax1.set_title('Overview: Pairs Distribution', fontsize=14)
    ax1.set_xticks(indices)
    ax1.set_xticklabels(concepts, rotation=45, ha='right')
    ax1.legend()

    # Plot 2
    ax2 = axes[1]
    sorted_actions = dict(sorted(action_counts.items(), key=lambda item: item[1], reverse=True))
    ax2.bar(sorted_actions.keys(), sorted_actions.values(), color='lightgreen', edgecolor='black')
    ax2.set_title('Overview: Actions Distribution', fontsize=14)
    ax2.tick_params(axis='x', rotation=45)
    
    plt.savefig(os.path.join(output_dir, "dataset_overview_final.png"), bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    manager = generate_dataset()
    
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(os.path.join(OUTPUT_DIR, PAIRS_DIR)): os.makedirs(os.path.join(OUTPUT_DIR, PAIRS_DIR))
        
    with open(os.path.join(OUTPUT_DIR, MASTER_FILE), 'w', encoding='utf-8') as f:
        json.dump(manager.master_data, f, indent=2, ensure_ascii=False)
    print(f"Master Index saved with full metadata keys!")
    
    for concept, pairs in manager.pairs_data.items():
        if pairs:
            with open(os.path.join(OUTPUT_DIR, PAIRS_DIR, f"pairs_{concept}.json"), 'w', encoding='utf-8') as f:
                json.dump(pairs, f, indent=2, ensure_ascii=False)
                
    run_sanity_checks(manager, OUTPUT_DIR)