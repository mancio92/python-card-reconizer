import os
import requests
import ijson

# -------------------------------
# Paths
# -------------------------------
JSON_PATH = "all_data_cards_mtg.json"
IMAGE_FOLDER = "final_fantasy_cards"
os.makedirs(IMAGE_FOLDER, exist_ok=True)

# -------------------------------
# Download all Final Fantasy card images
# -------------------------------
count = 0
with open(JSON_PATH, "r", encoding="utf-8") as f:
    cards = ijson.items(f, "item")
    for card in cards:
        if "final fantasy" not in card.get("editionName", "").lower():
            continue

        image_url = card.get("image_url")
        if not image_url:
            continue

        try:
            resp = requests.get(image_url, stream=True)
            if resp.status_code != 200:
                continue

            image_path = os.path.join(IMAGE_FOLDER, f"{card['id']}.jpg")
            with open(image_path, "wb") as out:
                for chunk in resp.iter_content(1024):
                    out.write(chunk)

            count += 1
            print(f"Downloaded {count}: {card.get('name')}")

        except Exception as e:
            print(f"⚠️ Failed {card.get('name')}: {e}")

print(f"✅ Download complete: {count} images saved in {IMAGE_FOLDER}")
