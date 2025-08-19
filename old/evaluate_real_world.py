import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet_v2 import ResNet50V2, preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model
from sklearn.preprocessing import LabelEncoder

# -------------------------------
# Load classifier
# -------------------------------
classifier = load_model("models/final_fantasy_classifier.h5")

# -------------------------------
# Load label classes
# -------------------------------
le = LabelEncoder()
le.classes_ = np.load("data/label_classes.npy", allow_pickle=True)

# -------------------------------
# Load feature extractor
# -------------------------------
base_model = ResNet50V2(weights='imagenet', include_top=False, input_shape=(224,224,3))
x = GlobalAveragePooling2D()(base_model.output)
feature_model = Model(inputs=base_model.input, outputs=x)

# -------------------------------
# Load image
# -------------------------------
img = Image.open("new_card.jpg").convert("RGB").resize((224, 224))
img_array = np.expand_dims(np.array(img), axis=0)
img_array = preprocess_input(img_array)

# -------------------------------
# Extract features
# -------------------------------
features = feature_model.predict(img_array)
features_flat = features.reshape(1, -1)

# -------------------------------
# Predict card ID and confidence
# -------------------------------
pred_probs = classifier.predict(features_flat)
pred_class = np.argmax(pred_probs, axis=1)[0]
pred_card_id = le.classes_[pred_class]
confidence = pred_probs[0][pred_class]

print(f"Predicted card ID: {pred_card_id}")
print(f"Confidence: {confidence*100:.2f}%")
