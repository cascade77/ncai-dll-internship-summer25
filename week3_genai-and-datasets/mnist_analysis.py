# import pandas as pd

# df = pd.read_csv("mnist_train.csv")

# print("Shape of dataset:", df.shape)

# print(df.head())

# print("Total Columns:", len(df.columns))

# label_counts = df.iloc[:, 0].value_counts().sort_index()
# print("\nSamples per digit:\n", label_counts)


# df_test = pd.read_csv("mnist_test.csv")
# print("Shape of test set:", df_test.shape)
# print(df_test['label'].value_counts())

# importing libraries, panda for handling datasets
# numpy for working with arrays
# tensorflow for working and training nns
# sklearn.model_selection to split data into training and validation sets
# sklearn/preprocessing for scaling/normalizing features

import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt



# Load MNIST CSV dataset
# df = pd.read_csv("mnist_train.csv")
df = pd.read_csv("C:/Users/HP/OneDrive/Desktop/tukllabs/german/mnist_train.csv")


# Split into features and labels
X = df.drop("label", axis=1).values #df.drop("label", axis=1)	Removes the "label" column from the dataframe to leave only pixel data. axis=1 means drop a column, not a row, .values	Converts the DataFrame to a NumPy array.
# X	This is now a matrix of size (number of images, 784) → input features.
y = df["label"].values
# y	The labels (0–9) representing the actual digit each image shows.

# Normalize pixel values (0–255) → (0–1)
X = X / 255.0
# The original pixel values are from 0 to 255. Neural networks work better when inputs are scaled down, typically between 0 and 1. So each pixel is divided by 255.

# Train/Validation split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.1, random_state=42)
# train_test_split(...)	Randomly splits the data into training and validation sets.
# test_size=0.1	10% of the data will go to the validation set.
# random_state=42	Ensures reproducibility of the split — you get the same split every time.
# X_train, y_train	Training data used to fit the model.
# X_val, y_val	Validation data used to check model performance during training.

# Define the model
model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(128, activation='relu', input_shape=(784,)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

# This is a Sequential model, meaning layers are stacked one after another.
# Dense(128, activation='relu', input_shape=(784,))	First hidden layer with 128 neurons, ReLU activation, and input shape = 784 (i.e., 28x28 pixels flattened).
# Dense(64, activation='relu')	Second hidden layer with 64 neurons and ReLU.
# Dense(10, activation='softmax')	Output layer with 10 neurons, one for each digit (0–9). Softmax gives probability scores for each digit.

# Compile
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
# optimizer='adam'	Adam optimizer, an efficient way to update weights during training. It adjusts learning rates automatically.
# loss='sparse_categorical_crossentropy'	Loss function for multi-class classification when labels are integer-encoded (not one-hot).
# metrics=['accuracy']	We want to track accuracy during training.


# Train
model.fit(X_train, y_train, epochs=5, validation_data=(X_val, y_val))

# model.fit(...)	Trains the model using the training data.
# epochs=5	The full training dataset is passed through the model 5 times.
# validation_data=(X_val, y_val)	Validates the model on unseen data after each epoch to track performance.

# Evaluate
# test_df = pd.read_csv("mnist_test.csv")
test_df = pd.read_csv("C:/Users/HP/OneDrive/Desktop/tukllabs/german/mnist_train.csv")
X_test = test_df.drop("label", axis=1).values / 255.0
y_test = test_df["label"].values

# Reads the test dataset from another file.	
# Drops the label to get features (X), and extracts the actual labels (y).	
# Normalizes pixel values like the training set.



test_loss, test_acc = model.evaluate(X_test, y_test)
print("Test accuracy:", test_acc)





from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Predict class labels
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)  # since output is one-hot encoded probs

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_classes)

from sklearn.metrics import classification_report

# Classification report
report = classification_report(y_test, y_pred_classes, digits=3)
print("\nClassification Report:\n", report)


# Display
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix on MNIST Test Set")
plt.show()


# model.evaluate(...)	Measures how well the model performs on the test set. Returns loss and accuracy.
# print(...)	Displays the final test accuracy.


# Summary of Key Concepts
# Dense Layer: Fully connected layer. Every neuron connects to every neuron in the next layer.

# ReLU: Only allows positive values to pass through (max(0, x)), speeding up learning.

# Softmax: Converts raw scores into probabilities that sum to 1 (used for classification).

# Adam Optimizer: Efficient, adaptive learning rate method.

# Crossentropy Loss: Measures how far the predicted probability distribution is from the actual label.

# Epoch: One full pass through the dataset.

# Batch Size: Not specified here (so uses default). It’s the number of samples processed before model updates.

# Validation: Helps detect overfitting — when the model memorizes training data but performs poorly on new data.

import matplotlib.pyplot as plt

# Show 10 sample images from the training set
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(X_train[i].reshape(28, 28), cmap="gray")
    plt.title(f"Label: {y_train[i]}")
    plt.axis("off")

plt.tight_layout()
plt.show()

import seaborn as sns

# Count how many samples per digit
label_counts = pd.Series(y).value_counts().sort_index()

sns.barplot(x=label_counts.index, y=label_counts.values)
plt.xlabel("Digit")
plt.ylabel("Number of Samples")
plt.title("MNIST Class Distribution")
plt.show()



