import json

COLORS = ["red", "blue", "green", "yellow", "black", "white", "purple", "orange", "pink", "gray", "brown"]

def get_color_from_text(text):
    text_lower = text.lower()
    for color in COLORS:
        if f" {color} " in f" {text_lower} ":
            return color
    return None

# שם הקובץ שלך
input_filename = '/home/gilio/LTX-Video/make_video/labeled_scenes_new_final.json'
output_filename = '/home/gilio/LTX-Video/make_video/labeled_scenes_new_finaly.json'

try:
    # 1. טעינת הקובץ
    with open(input_filename, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 2. מעבר על כל פריט והוספת הצבע
    for item in data:
        found_color = "none" # ערך ברירת מחדל אם לא נמצא צבע
        
        # נסה למצוא צבע בתוך התוויות (labels_static)
        if "labels_static" in item:
            for label in item["labels_static"]:
                detected = get_color_from_text(label)
                if detected:
                    found_color = detected
                    break
        
        # אם לא מצאנו בתוויות, ננסה בתיאור הסצנה (scene) - אופציונלי
        if found_color == "none" and "scene" in item:
            detected = get_color_from_text(item["scene"])
            if detected:
                found_color = detected

        # הוספת הקטגוריה החדשה לאובייקט
        item["color"] = found_color

    # 3. שמירת הקובץ החדש
    with open(output_filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)

    print(f" Done! The new file is saved as: {output_filename}")

except FileNotFoundError:
    print(f"The file {input_filename} was not found. Please make sure it is in the correct directory.")
except Exception as e:
    print(f"An error occurred: {e}")