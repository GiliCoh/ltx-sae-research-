import json

INPUT_PATH = "/home/gilio/LTX-Video/make_video/labeled_scenes_new_8.json"
OUTPUT_PATH = "/home/gilio/LTX-Video/make_video/labeled_scenes_new_final.json"

def get_gender(label: str) -> str:
    label = label.lower().strip()

    animals = {"dog", "cat", "fox", "horse", "bear", "elephant", "bird"}
    if label in animals:
        return "animal"

    # female
    female_keywords = [
        "girl", "teenage girl", "young woman", "woman in a red dress",
        "old woman", "woman"
    ]
    if any(k in label for k in female_keywords):
        return "female"

    # male
    male_keywords = [
        "boy", "teenage boy", "old man", "man",
        "soldier", "farmer", "police officer", "firefighter",
        "teacher", "doctor", "chef", "musician",
        "soccer player", "basketball player"
    ]
    if any(k in label for k in male_keywords):
        return "male"

    # things we don't want בקונספט
    ignore = {"robot"}
    if label in ignore:
        return "none"

    # ברירת מחדל – לא מסווג
    return "none"


def get_age(label: str) -> str:
    label = label.lower().strip()

    animals = {"dog", "cat", "fox", "horse", "bear", "elephant", "bird"}
    if label in animals:
        return "none"  # לא מקטלגים גיל לחיות

    if "old man" in label or "old woman" in label:
        return "old"

    if "boy" in label or "girl" in label or "teenage" in label or "young woman" in label:
        return "young"

    # רוב המקצועות/דמויות כלליות – בוגרים
    adult_keywords = [
        "soldier", "farmer", "police officer", "firefighter",
        "teacher", "doctor", "chef", "musician",
        "soccer player", "basketball player",
        "woman in a red dress", "person in a suit", "man", "woman"
    ]
    if any(k in label for k in adult_keywords):
        return "adult"

    if label == "robot":
        return "none"

    return "none"


def add_concepts_to_scenes(scenes):
    for scene in scenes:
        static_labels = scene.get("labels_static", [])
        if not static_labels:
            scene["concept_gender"] = "none"
            scene["concept_age"] = "none"
            continue

        # מניחים שיש תווית סטטית אחת עיקרית
        label = static_labels[0]

        scene["concept_gender"] = get_gender(label)
        scene["concept_age"] = get_age(label)

    return scenes


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    data = add_concepts_to_scenes(data)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Saved with concepts to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
