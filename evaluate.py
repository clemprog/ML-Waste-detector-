import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc
)
import json
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.preprocessing import label_binarize
import matplotlib.image as mpimg
import math

# Load the trained model and class index
model = tf.keras.models.load_model(r"C:\Users\clemc\Downloads\New ML Waste System\Training\Data\trained_model\waste_classifier.h5")
with open(r"C:\Users\clemc\Downloads\New ML Waste System\Training\Data\trained_model\class_indices.json", "r") as f:
    class_indices = json.load(f)
class_names = list(class_indices.keys())

# Load validation dataset
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
VAL_DIR = r"C:\Users\clemc\Downloads\New ML Waste System\Training\Data\test"

val_datagen = ImageDataGenerator(rescale=1./255)
val_data = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# Predict
predictions = model.predict(val_data)
y_pred = np.argmax(predictions, axis=1)
y_true = val_data.classes
y_prob = predictions

# 1. Classification Report
print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# 2. Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig(r"C:\Users\clemc\Downloads\New ML Waste System\evaluation\confusion_matrix.png")
plt.show()

# 3. ROC Curve for each class
y_true_bin = label_binarize(y_true, classes=list(range(len(class_names))))
fpr = dict()
tpr = dict()
roc_auc = dict()

plt.figure(figsize=(10, 8))
for i in range(len(class_names)):
    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])
    plt.plot(fpr[i], tpr[i], label=f"{class_names[i]} (AUC = {roc_auc[i]:.2f})")

plt.plot([0, 1], [0, 1], 'k--')
plt.title("ROC Curve per Class")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(r"C:\Users\clemc\Downloads\New ML Waste System\evaluation\roc_curve.png")
plt.show()

# 4. Show Misclassified Samples (Smaller, up to 100 in grid)
misclassified = []
for i, (pred, true) in enumerate(zip(y_pred, y_true)):
    if pred != true:
        misclassified.append((val_data.filepaths[i], class_names[true], class_names[pred]))

print(f"\nTotal Misclassified Samples: {len(misclassified)}")

# Show up to 100 misclassified images
max_images = min(100, len(misclassified))
cols = 10
rows = math.ceil(max_images / cols)

if max_images > 0:
    plt.figure(figsize=(20, 2 * rows))
    for idx in range(max_images):
        img_path, actual_label, predicted_label = misclassified[idx]
        img = mpimg.imread(img_path)

        plt.subplot(rows, cols, idx + 1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"True:{actual_label}\nPredicted:{predicted_label}", fontsize=8)

    plt.suptitle("Misclassified Validation Images", fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(r"C:\Users\clemc\Downloads\New ML Waste System\evaluation\misclassified_images.png")
    plt.show()
else:
    print("No misclassified images to display.")
