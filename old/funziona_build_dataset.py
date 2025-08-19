# file: feature_extraction_pipeline_tfjs.py
import os
import random
import json
import requests
import numpy as np
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import ijson

import tensorflow as tf
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.applications.resnet_v2 import preprocess_input
import tensorflowjs as tfjs

# -------------------------------
# Paths
# -------------------------------
JSON_PATH = "all_data_cards_mtg.json"
IMAGE_FOLDER = "final_fantasy_cards"
AUG_FOLDER = "augmented_cards"
DATA_FOLDER = "data"
SAVED_MODEL_PATH = "models/tf_saved_model/resnet50v2_extractor"
TFJS_GRAPH_PATH = "models/tfjs_graph_model/resnet50v2_extractor"

os.makedirs(IMAGE_FOLDER, exist_ok=True)
os.makedirs(AUG_FOLDER, exist_ok=True)
os.makedirs(DATA_FOLDER, exist_ok=True)
os.makedirs(os.path.dirname(SAVED_MODEL_PATH), exist_ok=True)
os.makedirs(os.path.dirname(TFJS_GRAPH_PATH), exist_ok=True)

# -------------------------------
# Load ResNet50V2 feature extractor
# -------------------------------
def load_resnet50v2_extractor():
    base_model = ResNet50V2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    x = GlobalAveragePooling2D()(base_model.output)
    extractor = Model(inputs=base_model.input, outputs=x)
    print("✅ ResNet50V2 feature extractor ready!")
    return extractor

extractor = load_resnet50v2_extractor()

# -------------------------------
# Image distortion / augmentation
# -------------------------------
def distort_image(img, num_distortions=5):
    distortions = [img]
    for _ in range(num_distortions):
        aug = img.copy()

        # Random rotation
        aug = aug.rotate(random.randint(-20, 20), expand=True, fillcolor=(255, 255, 255))

        # Random zoom
        scale = random.uniform(0.85, 1.15)
        aug = aug.resize((int(224 * scale), int(224 * scale)), Image.BICUBIC)
        aug = ImageOps.fit(aug, (224, 224), method=Image.BICUBIC)

        # Random border
        aug = ImageOps.expand(aug, border=random.randint(5, 20),
                              fill=tuple(random.randint(180, 255) for _ in range(3)))

        # Random enhancements
        if random.random() > 0.5:
            aug = aug.filter(ImageFilter.GaussianBlur(radius=random.uniform(0, 1.5)))
        if random.random() > 0.5:
            aug = ImageEnhance.Contrast(aug).enhance(random.uniform(0.7, 1.3))
        if random.random() > 0.5:
            aug = ImageEnhance.Color(aug).enhance(random.uniform(0.7, 1.3))
        if random.random() > 0.5:
            aug = ImageEnhance.Brightness(aug).enhance(random.uniform(0.7, 1.3))
        if random.random() > 0.5:
            aug = ImageEnhance.Sharpness(aug).enhance(random.uniform(0.7, 1.3))

        aug = aug.resize((224, 224))
        distortions.append(aug)
    return distortions

# -------------------------------
# Download and process cards
# -------------------------------
count = 0
with open(JSON_PATH, "r", encoding="utf-8") as f:
    cards = ijson.items(f, "item")
    for card in cards:
        #if count >= 10:
        #    break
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

            img = Image.open(image_path).convert("RGB").resize((224, 224))
            distorted_imgs = distort_image(img, num_distortions=8)

            for idx, aug_img in enumerate(distorted_imgs):
                arr = np.expand_dims(np.array(aug_img), axis=0)
                arr = preprocess_input(arr)
                features = extractor.predict(arr, verbose=0)  # (1, 2048)
                np.save(os.path.join(AUG_FOLDER, f"{card['id']}_aug{idx}_features.npy"), features)

            count += 1
            print(f"Processed {count}: {card.get('name')}")

        except Exception as e:
            print(f"⚠️ Failed {card.get('name')}: {e}")

print("✅ Feature extraction complete")

# -------------------------------
# Build dataset (X, y)
# -------------------------------
X, y = [], []
for file in os.listdir(AUG_FOLDER):
    if file.endswith("_features.npy"):
        f = np.load(os.path.join(AUG_FOLDER, file))
        X.append(f.flatten())  # (2048,)
        y.append(file.split("_aug")[0])  # card ID

X = np.array(X)
y = np.array(y)

np.save(os.path.join(DATA_FOLDER, "X_features.npy"), X)
np.save(os.path.join(DATA_FOLDER, "y_labels.npy"), y)

print(f"✅ Saved dataset: {X.shape[0]} samples, {X.shape[1]} features")

# -------------------------------
# Export as TF SavedModel + TFJS GraphModel
# -------------------------------
@tf.function(input_signature=[tf.TensorSpec([None, 224, 224, 3], tf.float32)])
def serve(x):
    features = extractor(x, training=False)
    return {"features": features}

tf.saved_model.save(extractor, SAVED_MODEL_PATH, signatures={"serving_default": serve})
print(f"✅ SavedModel created at {SAVED_MODEL_PATH}")

tfjs.converters.convert_tf_saved_model(SAVED_MODEL_PATH, TFJS_GRAPH_PATH)
print(f"✅ TFJS GraphModel saved at {TFJS_GRAPH_PATH}")
