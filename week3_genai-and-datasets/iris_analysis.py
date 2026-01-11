
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# === Load data ===
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

# === Create DataFrame ===
df = pd.DataFrame(X, columns=feature_names)
df['target'] = y
df['class'] = df['target'].map({i: name for i, name in enumerate(target_names)})

# === 1. CLASS DISTRIBUTION ===
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='class', palette='pastel')
plt.title("Class Distribution in Iris Dataset")
plt.xlabel("Class")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("iris_class_distribution.png", dpi=300)
plt.show()

# === 2. FEATURE VALUES FOR FIRST 10 SAMPLES ===
plt.figure(figsize=(15, 6))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.bar(feature_names, X[i], color='lightblue')
    plt.title(f"Sample {i}\n{target_names[y[i]]}", fontsize=9)
    plt.xticks(rotation=90)
    plt.tight_layout()

plt.suptitle("Feature Values for First 10 Iris Samples", y=1.05, fontsize=14)
plt.savefig("iris_sample_features.png", dpi=300, bbox_inches='tight')
plt.show()

# === 3. TRAIN A MODEL AND SHOW CONFUSION MATRIX ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = DecisionTreeClassifier()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Plot confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix on Iris Test Set")
plt.savefig("iris_confusion_matrix.png", dpi=300)
plt.show()
