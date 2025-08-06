import os
import warnings
import cv2
import keras
import matplotlib.pyplot as plt
import matplotlib.style as style
import numpy as np
import pandas as pd
from PIL import Image
from keras import models, layers, optimizers
from keras.applications import VGG16
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.layers import Dense, Dropout, Flatten
from keras.models import Model
from keras.preprocessing import image as image_utils
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from keras.optimizers import Adam  # Import Adam optimizer

gestures = {'L_': 'L', 'fi': 'E', 'ok': 'F', 'pe': 'V', 'pa': 'B', '1_': '1', '2_': '2', '3_': '3', '4_': '4', '5_': '5', '6_': '6', '7_': '7', '8_': '8', '9_': '9', 'a_': 'A', 'c_': 'C', 'd_': 'D', 'g_': 'G', 'h_': 'H', 'i_': 'I', 'k_': 'K', 'o_': 'O', 'q_': 'Q', 'r_': 'R', 's_': 'S', 'u_': 'U', 'w_': 'W'}
gestures_map = {'E': 0, 'L': 1, 'F': 2, 'V': 3, 'B': 4, '1': 5, '2': 6, '3': 7, '4': 8, '5': 9, '6': 10, '7': 11, '8': 12, '9': 13, 'A': 14, 'C': 15, 'D': 16, 'G': 17, 'H': 18, 'I': 19, 'K': 20, 'O': 21, 'Q': 22, 'R': 23, 'S': 24, 'U': 25, 'W': 26}
gesture_names = {0: 'E', 1: 'L', 2: 'F', 3: 'V', 4: 'B', 5: '1', 6: '2', 7: '3', 8: '4', 9: '5', 10: '6', 11: '7', 12: '8', 13: '9', 14: 'A', 15: 'C', 16: 'D', 17: 'G', 18: 'H', 19: 'I', 20: 'K', 21: 'O', 22: 'Q', 23: 'R', 24: 'S', 25: 'U', 26: 'W'}

image_path = 'data'
models_path = 'model/model_test.keras'
imageSize = 224

def process_image(path):
    img = Image.open(path)
    img = img.resize((imageSize, imageSize))
    img = np.array(img)
    return img

def process_data(X_data, y_data):
    resized_images = []
    for img in X_data:
        if img.ndim == 2:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            resized_images.append(img_rgb)
        else:
            resized_img = cv2.resize(img, (imageSize, imageSize))
            resized_images.append(resized_img)
    X_data = np.array(resized_images, dtype='float32')
    X_data /= 255.0
    y_data = np.array(y_data)
    y_data = to_categorical(y_data)
    return X_data, y_data

def walk_file_tree(image_path):
    X_data = []
    y_data = []
    for directory, subdirectories, files in os.walk(image_path):
        for file in files:
            if not file.startswith('.'):
                path = os.path.join(directory, file)
                gesture_name = gestures[file[0:2]]
                y_data.append(gestures_map[gesture_name])
                X_data.append(process_image(path))
    X_data, y_data = process_data(X_data, y_data)
    return X_data, y_data

X_data, y_data = walk_file_tree(image_path)
X_train, X_test, y_train, y_test = train_test_split(X_data, y_data, test_size=0.2, random_state=12, stratify=y_data)

datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)
datagen.fit(X_train)

base_model = VGG16(weights='imagenet', include_top=False, input_shape=(imageSize, imageSize, 3))
x = base_model.output
x = Flatten()(x)
x = Dense(128, activation='relu', name='fc1')(x)
x = Dense(128, activation='relu', name='fc2')(x)
x = Dense(128, activation='relu', name='fc2a')(x)
x = Dense(128, activation='relu', name='fc3')(x)
x = Dropout(0.5)(x)
x = Dense(64, activation='relu', name='fc4')(x)
predictions = Dense(len(gesture_names), activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=predictions)

for layer in base_model.layers[:15]:
    layer.trainable = False
for layer in base_model.layers[15:]:
    layer.trainable = True

model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])

model_checkpoint = ModelCheckpoint(filepath=models_path, save_best_only=True)
early_stopping = EarlyStopping(monitor='val_accuracy', patience=10, verbose=1, mode='max', restore_best_weights=True)

model.fit(datagen.flow(X_train, y_train, batch_size=64),
          epochs=5,
          validation_data=(X_test, y_test),
          verbose=1,
          callbacks=[early_stopping, model_checkpoint])

model.save('model/model_test.keras')
