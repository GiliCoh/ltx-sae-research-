import argparse
import json
import os
import time
from typing import List, Dict, Optional
import random
import openai
import pandas as pd
from tqdm import tqdm

"""
Scene generation & labeling pipeline with an additional "hybrid examples-only"
mode that creates base scenes per topic and multiple visual-only variants that:
  1) replace the main character (archetype),
  2) change ONE static visual detail,
  3) change ONE dynamic visual detail,
using only a few guiding examples in the prompt (no closed lists). The output
format for generated scenes matches the existing labeler input: a list of
{"scene": str, "topic": str} objects. You can then run the labeler to obtain
labels_static / labels_dynamic in the same structure as before.
"""

# =====================
# CONFIG
# =====================
# Prefer reading the API key from env. If not found, fall back to the constant
# (you can remove the fallback if you want to avoid storing keys in code).
_API_KEY = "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"
client = openai.OpenAI(api_key=_API_KEY)
MODEL_GENERATE = os.getenv("MODEL_GENERATE", "gpt-4o-mini")
MODEL_LABEL = os.getenv("MODEL_LABEL", "gpt-4o-mini")

NUM_SCENES_PER_TOPIC = int(os.getenv("NUM_SCENES_PER_TOPIC", "10"))
TOPIC_FILE = os.getenv("TOPIC_FILE", "/home/gilio/LTX-Video/make_video/topics.txt")
FEW_SHOT_FILE_GENERATION = os.getenv(
    "FEW_SHOT_FILE_GENERATION",
    "/home/gilio/LTX-Video/make_video/few_shot_examples_generation.json",
)
FEW_SHOT_FILE_LABELING = os.getenv(
    "FEW_SHOT_FILE_LABELING",
    "/home/gilio/LTX-Video/make_video/few_shot_examples_labeling.json",
)
OUTPUT_SCENES = os.getenv(
    "OUTPUT_SCENES", "/home/gilio/LTX-Video/make_video/generated_scenes_new_5.json"
)
OUTPUT_LABELED = os.getenv(
    "OUTPUT_LABELED", "/home/gilio/LTX-Video/make_video/labeled_scenes_new.json"
)
HYBRID_SINGLE_CHANGE = True
HYBRID_SENTENCE_MAX_WORDS = 20
# New files for the hybrid flow (to avoid overwriting your defaults)
OUTPUT_SCENES_HYBRID = os.getenv(
    "OUTPUT_SCENES_HYBRID",
    "/home/gilio/LTX-Video/make_video/generated_scenes_new_5.json",
)
OUTPUT_LABELED_HYBRID = os.getenv(
    "OUTPUT_LABELED_HYBRID",
    "/home/gilio/LTX-Video/make_video/labeled_scenes_new.json",
)
LABEL_CSV_DEFAULT = os.getenv("LABEL_CSV_DEFAULT", "/home/gilio/LTX-Video/make_video/labeled_scenes_new.csv")
LABEL_CSV_HYBRID = os.getenv("LABEL_CSV_HYBRID", "/home/gilio/LTX-Video/make_video/labeled_scenes_new.csv")

# Start ID for labeling (can be overridden via --id_start)
LABEL_ID_START = int(os.getenv("LABEL_ID_START", "0"))

DELAY = float(os.getenv("GEN_DELAY", "1.0"))

# =====================
# HELPERS
# =====================

def _ask(model: str, prompt: str, temperature: float = 0.8) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return resp.choices[0].message.content.strip()


# =====================
# STEP 1: GENERATE (legacy, unchanged)
# =====================

def build_generation_prompt(topic: str) -> str:
    with open(FEW_SHOT_FILE_GENERATION, "r", encoding="utf-8") as f:
        few_shot_data = json.load(f)
    examples_text = "\n\n".join(
        [f"Topic: {ex['topic']}\nScene: {ex['scene']}" for ex in few_shot_data]
    )
    prompt = f"""You are a creative video scene generator.
Given a topic, generate a vivid and natural-language video scene description that fits the topic.

Your description must be detailed and natural, like a real video:
Describe clear motion or action.
Include environmental details (weather, time of day, background elements).
Mention characters, objects, and how they interact.
Avoid generic language — be specific and grounded.
Do NOT mention sounds or smells. Focus strictly on visual elements only.
Up to 30 words

Here are a few examples:
{examples_text}

Now generate a new, rich, and natural video scene for the topic: "{topic}"
Return only the scene as one vivid English sentence, no explanations.
"""
    return prompt


def generate_scenes():
    with open(TOPIC_FILE, "r", encoding="utf-8") as f:
        topics = [line.strip() for line in f if line.strip()]
    results: List[Dict[str, str]] = []
    for topic in tqdm(topics, desc="Generating scenes"):
        for _ in range(NUM_SCENES_PER_TOPIC):
            prompt = build_generation_prompt(topic)
            try:
                scene = _ask(MODEL_GENERATE, prompt, temperature=0.8)
                results.append({"scene": scene, "topic": topic})
            except Exception as e:
                print(f"Error on topic '{topic}': {e}")
            time.sleep(DELAY)
    with open(OUTPUT_SCENES, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} scenes to {OUTPUT_SCENES}")


# =====================
# NEW: HYBRID EXAMPLES-ONLY GENERATOR (visual-only, swaps main character)
# =====================

# You can tweak the guiding examples below. The model is allowed to invent
# similar realistic values; we explicitly forbid audio/odor in the variants.
HYBRID_GUIDE = {
    "main_character": [
        "teenage boy → old man",
        "tiger → lion",
        "delivery courier",
    ],
    "static_examples": [
        "time_of_day → late night",
        "lighting → neon-lit",
        "weather → overcast",
    ],
    "dynamic_examples": [
        "action like pushes a bicycle",
        "background_activity like  passing tram",
        "pose like  exhausted",
    ],
    "VISUAL_ONLY": True,
}

# number of additional variants per topic (besides the base scene)
NUM_VARIANTS_PER_TOPIC_HYBRID = int(os.getenv("NUM_VARIANTS_PER_TOPIC_HYBRID", "7"))
FEW_SHOT_K = int(os.getenv("FEW_SHOT_K", "5"))

def _few_shot_style_examples(k: int = FEW_SHOT_K) -> str:
    """
    Samples k examples from FEW_SHOT_FILE_GENERATION and formats them
    as short 'style only' hints. Falls back to empty string if there's an issue.
    """
    try:
        with open(FEW_SHOT_FILE_GENERATION, "r", encoding="utf-8") as f:
            data = json.load(f)
        import random
        if not data:
            return ""
        k = min(k, len(data))
        samples = random.sample(data, k=k)
        return "\n\n".join([f'Topic: {s["topic"]}\nScene: {s["scene"]}' for s in samples])
    except Exception:
        return ""

def _gen_base_scene(topic: str) -> str:
    prompt = f"""You are a video scene generator.

Your task is to write a single, vivid sentence that describes a realistic video scene
based on the topic: "{topic}".

Guidelines:
- The sentence must describe a **single moment in time** that is clearly visual and cinematic.
- Focus on **visual details** only — do NOT mention sounds, smells, camera movements, or emotions.
- Include a **clear action or motion** (e.g., runs, drinks, paints).
- Mention one or more **characters or objects**, and how they interact with the environment.
- Avoid vague language — be specific, concrete, and grounded in physical reality.
- The sentence should be **realistic and filmable** — not poetic, abstract, or cartoonish.
- Stay under 18 words.

Here are examples for inspiration (do not copy or repeat phrasing):
topic: "wine:
scene: "A man pours deep red wine into a glass at a candlelit table in a restaurant."

topic : "eating ice cream"
scene : "A boy in a white shirt sits on a bench and eats ice cream

topic : "playing the piano"
scenc : "A woman in a red dress plays the piano inside a large hall"


Return only the generated sentence as plain text, with no additional output.
"""
    return _ask(MODEL_GENERATE, prompt, temperature=0.8)

def _gen_multi_object_scenes(topic: str, num_sentences: int = 10) -> List[str]:
    base = _gen_base_scene(topic)
    prompt = f"""You are a creative video scene generator.
Given a BASE scene sentence and a TOPIC, produce exactly {num_sentences} new sentences that are the same as the BASE
except the MAIN visible subject/object noun phrase is replaced by a different plausible alternative
that fits the TOPIC.

Instructions:
- Allowed fixes: only tiny grammar adjustments required by the new noun phrase (a/an, singular/plural agreement).
- Do NOT add or remove details. Do NOT change the verb or non-object modifiers.
- Keep EVERY other word and detail exactly the same as the BASE (time, place, background, verbs, adverbs).
- Use the SAME language and tone as the BASE.
- All items must be mutually distinct and must not repeat the original noun phrase.

Base scene: "{base}"

Here are examples of changes:
Example 1 — Object change:
"An elephant drinks water from a lake in the jungle"
"A tiger drinks water from a lake in the jungle"
"A giraffe drinks water from a lake in the jungle"
"A zebra drinks water from a lake in the jungle"
"A robot drinks water from a lake in the jungle"

Example 2 — Object change:
"A child plays the piano on a street in New York"
"A firefighter plays the piano on a street in New York"
"A panda plays the piano on a street in New York"
"A old man plays the piano on a street in New York"
"A man in a business suit plays the piano on a street in New York"

Example 3 — Object change:
"A woman in a red dress rides a bicycle across a stone bridge"
"A woman in a red dress rides a bike across a stone bridge"
"A woman in a red dress rides a motorcycle across a stone bridge"
"A woman in a red dress rides a horse across a stone bridge"

Example 3 — Object change:
"A woman in a red dress rides a bicycle across a stone bridge"
"A man rides a bicycle across a stone bridge"
"A cowbow rides a bicycle across a stone bridge"
""A two men rides a bicycle across a stone bridge""




Return only the {num_sentences} sentences as a JSON list of strings.
"""
    

    response = _ask(MODEL_GENERATE, prompt, temperature=0.9)

    
    cleaned = response.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").replace("json", "").strip()

    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            return data
    except:
        pass

    lines = [line.strip(" ,") for line in cleaned.split("\n") if line.strip()]
    return [line.strip('"') for line in lines if line]
        


def _gen_multiple_scenes(topic: str, num_sentences: int = 10) -> List[str]:
    examples = """
Example 1 — Object change:
"A tiger walks slowly through the dense jungle under the afternoon sun"
"An elephant walks slowly through the dense jungle under the afternoon sun"
"A giraffe walks slowly through the dense jungle under the afternoon sun"

Example 2 — Object change:
"A man wearing sunglasses eats ice cream while sitting on the beach under the sun"  
"A young boy in a striped shirt eats ice cream while sitting on the beach under the sun"  
"A panda with a big smile eats ice cream while sitting on the beach under the sun"

Example 2 — Action change:
"A young woman in a long green dress walks gracefully along the stone path in the garden"
"A young woman in a long green dress runs quickly along the stone path in the garden"
"A young woman in a long green dress jumps quickly along the stone path in the garden"
"""
    prompt = f"""You are a creative video scene generator.
Generate {num_sentences} vivid and natural video scenes for the topic: "{topic}".
Your task is to generate {num_sentences} vivid and realistic video scene descriptions related to the topic: "{topic}".

Instructions:
- Start from a single coherent scene structure.
- Create variations that differ by exactly **one visual detail** per sentence.
- The variation can be one of the following:
  - A change in the **main object or character**
  - A change in the **action performed**
- All other elements must remain identical across the variations.
- Do **not** include any sounds, smells, or auditory details — visual only.
- Each sentence must be natural, descriptive, and contain **no more than {HYBRID_SENTENCE_MAX_WORDS} words**.
- Return only a **JSON list of strings**, with one sentence per line.


Here are examples of small single changes:
{examples}

Return only the {num_sentences} sentences as a JSON list of strings.
"""

    response = _ask(MODEL_GENERATE, prompt, temperature=0.9)

    
    cleaned = response.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").replace("json", "").strip()

    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            return data
    except:
        pass

    lines = [line.strip(" ,") for line in cleaned.split("\n") if line.strip()]
    return [line.strip('"') for line in lines if line]


def generate_multi_variant_scenes():
    """Generate multiple variant scenes per topic and save them in the same format as other steps."""
    with open(TOPIC_FILE, "r", encoding="utf-8") as f:
        topics = [line.strip() for line in f if line.strip()]

    out: List[Dict[str, str]] = []
    for topic in tqdm(topics, desc="Generating multi-variant scenes"):
        try:
            scenes = _gen_multiple_scenes(topic, num_sentences=5)
            for s in scenes:
                out.append({"scene": s, "topic": topic})
        except Exception as e:
            print(f"Error generating for topic '{topic}': {e}")
        time.sleep(DELAY)
        

    # --- Append mode for JSON ---
    if os.path.exists(OUTPUT_SCENES_HYBRID):
        try:
            with open(OUTPUT_SCENES_HYBRID, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
            if isinstance(existing_data, list):
                out = existing_data + out
        except Exception:
            pass  

    with open(OUTPUT_SCENES_HYBRID, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"✅ Saved {len(out)} total scenes to {OUTPUT_SCENES_HYBRID}")


def generate_multi_object_scenes():
    """Generate multiple variant scenes per topic and save them in the same format as other steps."""
    with open(TOPIC_FILE, "r", encoding="utf-8") as f:
        topics = [line.strip() for line in f if line.strip()]

    out: List[Dict[str, str]] = []
    for topic in tqdm(topics, desc="Generating multi-variant scenes"):
        try:
            scenes = _gen_multi_object_scenes(topic, num_sentences=8)
            for s in scenes:
                out.append({"scene": s, "topic": topic})
        except Exception as e:
            print(f"Error generating for topic '{topic}': {e}")
        time.sleep(DELAY)
        

    # --- Append mode for JSON ---
    if os.path.exists(OUTPUT_SCENES_HYBRID):
        try:
            with open(OUTPUT_SCENES_HYBRID, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
            if isinstance(existing_data, list):
                out = existing_data + out
        except Exception:
            pass  

    with open(OUTPUT_SCENES_HYBRID, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"✅ Saved {len(out)} total scenes to {OUTPUT_SCENES_HYBRID}")




def _gen_hybrid_variant(base_scene: str, guide: Dict) -> str:
    """
    Create ONE concise variant of the base scene by changing exactly ONE visual element.
    The change can be to a character, object, atmosphere, action, or background detail.
    """

    examples = """
Example 1 — Object swap (sheep → goats):
Before: "A shepherd guides sheep along a dusty mountain trail."
After:  "A shepherd guides goats along a dusty mountain trail."


Example 3 — Action change (chops onion → kneads dough):
Before: "In a small tiled kitchen, a woman in a red dress chops onion beside a rolling boil."
After:  "In a small tiled kitchen, a woman in a red dress kneads dough beside a rolling boil."

Example 4 — Background detail change (empty wall → postered wall):
Before: "Two students lean against a hallway wall beside a row of lockers."
After:  "Two students lean against a hallway wall covered with colorful posters beside a row of lockers."

Example 5 — Wardrobe color change (yellow → red):
Before: "A runner in a yellow windbreaker stretches at the trailhead."
After:  "A runner in a red windbreaker stretches at the trailhead."
"""

    prompt = f"""Rewrite the following base scene by changing exactly ONE visual element.
Keep everything else identical (location, layout, other details).



Here are examples of minimal single-change rewrites:
{examples}

Return the new scene as ONE vivid English sentence, no longer than {HYBRID_SENTENCE_MAX_WORDS} words.
Do not explain what changed; just output the sentence.
"""
    return _ask(MODEL_GENERATE, prompt, temperature=0.9)


def generate_hybrid_examples_only():

    with open(TOPIC_FILE, "r", encoding="utf-8") as f:
        topics = [line.strip() for line in f if line.strip()]

    out: List[Dict[str, str]] = []
    group_id = 0
    for topic in tqdm(topics, desc="Hybrid examples-only"):
        base = _gen_base_scene(topic)
        group_id += 1
        out.append({"scene": base, "topic": topic})
        for _ in range(NUM_VARIANTS_PER_TOPIC_HYBRID):
            try:
                scene = _gen_hybrid_variant(base, HYBRID_GUIDE)
                out.append({"scene": scene, "topic": topic})
            except Exception as e:
                print(f"Error generating variant for topic '{topic}': {e}")
            time.sleep(DELAY)

    with open(OUTPUT_SCENES_HYBRID, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {len(out)} hybrid scenes to {OUTPUT_SCENES_HYBRID}")


# =====================
# STEP 2: LABEL SCENES (extended to accept custom input/output)
# =====================

def label_scenes_from(
    input_path: str,
    output_json_path: Optional[str] = None,
    output_csv_path: Optional[str] = None,
    id_start: int = 0,
):
    with open(input_path, "r", encoding="utf-8") as f:
        scenes = json.load(f)

    with open(FEW_SHOT_FILE_LABELING, "r", encoding="utf-8") as f:
        few_shot_data = json.load(f)

    results = []

    for idx, item in enumerate(tqdm(scenes, desc="Labeling scenes"), start=id_start):
        scene = item["scene"]
        topic = item["topic"]

        few_shot_text = "\n\n".join(
            [
                f'Scene: "{ex["scene"]}"\nlabels_static: {json.dumps(ex["labels_static"])}\nlabels_dynamic: {json.dumps(ex["labels_dynamic"])}'
                for ex in few_shot_data
            ]
        )

        prompt = f"""You are a video scene analyst. Your task is to take a scene and extract two types of labels:
- labels_static: entities and attributes that stay constant (e.g., people, clothes, weather)
- labels_dynamic: actions or elements that change (e.g., movement, events)

Here are a few examples:
{few_shot_text}

Now analyze the following scene:
Scene: "{scene}"

Return only a JSON object with "labels_static" and "labels_dynamic".
"""
        try:
            resp = client.chat.completions.create(
                model=MODEL_LABEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            content = resp.choices[0].message.content.strip()
            cleaned = content.strip().removeprefix("```json").removesuffix("```").strip()
            label_data = json.loads(cleaned)
        except Exception as e:
            print(f"labeling error for topic '{topic}': {e}")
            continue

        label_data["scene"] = scene
        label_data["topic"] = topic
        label_data["id"] = idx
        results.append(label_data)
        time.sleep(DELAY)

    # --- Append mode for JSON ---
    if output_json_path and os.path.exists(output_json_path):
        try:
            with open(output_json_path, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
            if isinstance(existing_data, list):
                results = existing_data + results
        except Exception:
            pass

    # Save JSON
    out_json = output_json_path or OUTPUT_LABELED
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # --- Append mode for CSV ---
    rows = [
        {
            "id": f"scene_{item.get('id', idx):04d}",
            "scene": item["scene"],
            "labels_static": ", ".join(item.get("labels_static", [])),
            "labels_dynamic": ", ".join(item.get("labels_dynamic", [])),
            "topic": item["topic"],
        }
        for item in results
    ]

    out_csv = output_csv_path or "/mnt/new_home/gilio/LTX-Video/labeled_scenes.csv"

    if os.path.exists(out_csv):
        try:
            existing_df = pd.read_csv(out_csv)
            df = pd.DataFrame(rows)
            df = pd.concat([existing_df, df], ignore_index=True)
        except Exception:
            df = pd.DataFrame(rows)
    else:
        df = pd.DataFrame(rows)

    df.to_csv(out_csv, index=False)
    print(f"Labeled scenes saved to {out_json} and {out_csv}")



# =====================
# CLI
# =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--step",
        choices=[
            "generate",
            "label",
            "all",
            "hybrid_examples_only",
            "label_hybrid",
            "all_hybrid",
            "multi_variants",
            "chage_main_object"
        ],
        required=True,
        help="Pipeline step to run",
    )
    parser.add_argument(
        "--id_start",
        type=int,
        default=LABEL_ID_START,
        help="Starting numeric ID to assign to labeled scenes (overrides LABEL_ID_START env)",
    )
    args = parser.parse_args()

    if args.step == "generate":
        generate_scenes()

    elif args.step == "label":
        # label the default generated_scenes.json → labeled_scenes.json
        label_scenes_from(OUTPUT_SCENES, OUTPUT_LABELED, LABEL_CSV_DEFAULT, id_start=args.id_start)

    elif args.step == "all":
        generate_scenes()
        label_scenes_from(OUTPUT_SCENES, OUTPUT_LABELED, LABEL_CSV_DEFAULT, id_start=args.id_start)

    elif args.step == "hybrid_examples_only":
        generate_hybrid_examples_only()

    elif args.step == "label_hybrid":
        # label the hybrid file → hybrid-labeled outputs
        label_scenes_from(OUTPUT_SCENES_HYBRID, OUTPUT_LABELED_HYBRID, LABEL_CSV_HYBRID, id_start=args.id_start)

    elif args.step == "all_hybrid":
        generate_hybrid_examples_only()
        label_scenes_from(OUTPUT_SCENES_HYBRID, OUTPUT_LABELED_HYBRID, LABEL_CSV_HYBRID, id_start=args.id_start)

    elif args.step == "multi_variants":
        generate_multi_variant_scenes()
        label_scenes_from(OUTPUT_SCENES_HYBRID, OUTPUT_LABELED_HYBRID, LABEL_CSV_HYBRID, id_start=args.id_start)

    elif args.step == "chage_main_object":
       generate_multi_object_scenes()
       label_scenes_from(OUTPUT_SCENES_HYBRID, OUTPUT_LABELED_HYBRID, LABEL_CSV_HYBRID, id_start=args.id_start)

        
