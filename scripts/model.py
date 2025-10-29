import os
import matplotlib.pyplot as plt
import numpy as np
from keras.src.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# --- Tham số ---
IMG_HEIGHT, IMG_WIDTH = 224, 224
BATCH_SIZE = 32
EPOCHS = 50

# --- Đường dẫn ---
train_dir = 'garbage/train'
validation_dir = 'garbage/validation'

MODEL_PATH = 'garbage_classification_model.h5'

# =================================================================
# !!! ĐÂY LÀ DÒNG ĐÃ ĐƯỢC SỬA !!!
# Tự động lưu biểu đồ vào thư mục static/
PLOT_PATH = 'static/training_plot.png' 
# =================================================================


# --- Xoá file cũ nếu tồn tại ---
for file_path in [MODEL_PATH, PLOT_PATH]:
    if os.path.exists(file_path):
        os.remove(file_path)
        print(f"Đã xoá file cũ: {file_path}")

# --- 1. Data Generators ---
train_image_generator = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

validation_image_generator = ImageDataGenerator(rescale=1./255)

train_data_gen = train_image_generator.flow_from_directory(
    train_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True)

val_data_gen = validation_image_generator.flow_from_directory(
    validation_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False)

num_classes = train_data_gen.num_classes
print(f"Phát hiện được {num_classes} lớp (classes).")
print("Chi tiết các lớp được tìm thấy (class map):")
print(train_data_gen.class_indices)


# --- 1.5. TÍNH TOÁN CLASS WEIGHTS (CÂN BẰNG) ---
print("\nĐang tính toán trọng số (class weights) để cân bằng...")
labels = train_data_gen.classes
class_indices = np.unique(labels)
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=class_indices,
    y=labels
)
class_weight_dict = dict(zip(class_indices, class_weights))
print("Tính toán trọng số hoàn tất:")
print(class_weight_dict)
print("-" * 30)

# --- 2. Xây dựng mô hình ---
model = keras.Sequential([
    keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    layers.Conv2D(32, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(256, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(512, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),

    layers.Dense(num_classes, activation='softmax')
])

model.summary()

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss',
                           patience=10,
                           restore_best_weights=True)

reduce_lr = ReduceLROnPlateau(monitor='val_loss',
                              factor=0.2,
                              patience=5,
                              min_lr=1e-6)

# --- 3. Huấn luyện mô hình ---
print("Bắt đầu huấn luyện (đã có cân bằng trọng số)...")
history = model.fit(
    train_data_gen,
    epochs=EPOCHS,
    validation_data=val_data_gen,
    class_weight=class_weight_dict,
    callbacks=[early_stop, reduce_lr]
)

# --- 4. Hoàn thiện: Lưu model và Vẽ đồ thị ---

model.save(MODEL_PATH)
print(f"Đã lưu model tại: {MODEL_PATH}")

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs_range = range(len(history.history['accuracy']))

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')

plt.savefig(PLOT_PATH)
print(f"Đã lưu đồ thị tại: {PLOT_PATH}") # Bây giờ sẽ in ra 'static/training_plot.png'