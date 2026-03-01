import os
import cv2
import numpy as np
import kagglehub
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

print("Downloading dataset from KaggleHub...")

# Download dataset automatically
dataset_path = kagglehub.dataset_download(
    "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"
)

print("Dataset downloaded at:", dataset_path)

train_path = os.path.join(dataset_path, "Train")

data = []
labels = []
classes = 43

print("Loading and preprocessing images...")

for i in range(classes):
    folder = os.path.join(train_path, str(i))
    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)

        img = cv2.imread(img_path)
        img = cv2.resize(img, (32, 32))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        data.append(img)
        labels.append(i)

data = np.array(data)
labels = np.array(labels)

data = data.reshape(data.shape[0], 32, 32, 1)
data = data / 255.0

labels = to_categorical(labels, 43)

print("Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

print("Building CNN model...")

model = Sequential()

model.add(Conv2D(32, (5,5), activation='relu', input_shape=(32,32,1)))
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Conv2D(64, (5,5), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Conv2D(128, (3,3), activation='relu'))

model.add(Flatten())
model.add(Dense(512, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(43, activation='softmax'))

model.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=0.001),
    metrics=['accuracy']
)

print("Training model...")

model.fit(
    X_train, y_train,
    epochs=15,
    batch_size=64,
    validation_data=(X_test, y_test)
)

print("Saving model...")

model.save("model.h5")

print("Training complete. Model saved as model.h5")