import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# -------------------------------
# Load trained model
# -------------------------------
model = load_model("models/final_fantasy_classifier.h5")

# -------------------------------
# Load test features and labels
# -------------------------------
X_test = np.load("data/X_test_features.npy")
y_test = np.load("data/y_test_labels.npy")

# -------------------------------
# Predict
# -------------------------------
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)

# -------------------------------
# Load label classes
# -------------------------------
le = LabelEncoder()
le.classes_ = np.load("data/label_classes.npy", allow_pickle=True)

# -------------------------------
# Print classification report
# -------------------------------
print(classification_report(y_test, y_pred_classes, target_names=le.classes_))

# -------------------------------
# Confusion matrix
# -------------------------------
cm = confusion_matrix(y_test, y_pred_classes)
plt.figure(figsize=(12,12))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()
