import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = "merged_dataset"
IMG_SIZE = (128, 128)
BATCH_SIZE = 64
EPOCHS = 5

print("="*60)
print("BASELINE: обучение только новых слоёв (5 эпох, без весов, без аугментации)")
print("="*60)

print("\nЗагрузка данных...")

train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_gen = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_gen = val_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

print(f"\nКлассы: {train_gen.class_indices}")
print(f"Тренировочных: {train_gen.samples}")
print(f"Валидационных: {val_gen.samples}")

print("\nСоздание модели...")

base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
)
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(3, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

print(f"\nОбучение на {EPOCHS} эпох...")
print("="*50)

history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    verbose=1
)

model.save('baseline_model.h5')
print("\nBaseline модель сохранена как 'baseline_model.h5'")

print("\nОценка Baseline модели")
print("="*50)

y_true = val_gen.classes
y_pred = np.argmax(model.predict(val_gen, verbose=0), axis=1)

print("\nClassification Report:")
print("-"*50)
report = classification_report(y_true, y_pred, target_names=['Свежий', 'Сомнительный', 'Гнилой'])
print(report)

loss, acc = model.evaluate(val_gen, verbose=0)
print(f"\nОбщая точность: {acc:.2%}")

with open('baseline_report.txt', 'w', encoding='utf-8') as f:
    f.write("BASELINE МОДЕЛЬ (5 эпох, только новые слои, без весов, без аугментации)\n")
    f.write("="*50 + "\n\n")
    f.write(f"Общая точность: {acc:.2%}\n\n")
    f.write("Classification Report:\n")
    f.write(report)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history['accuracy'], 'b-', label='Тренировочная точность')
axes[0].plot(history.history['val_accuracy'], 'r-', label='Валидационная точность')
axes[0].set_xlabel('Эпоха')
axes[0].set_ylabel('Точность')
axes[0].set_title('Динамика точности (Baseline, без аугментации)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['loss'], 'b-', label='Тренировочная ошибка')
axes[1].plot(history.history['val_loss'], 'r-', label='Валидационная ошибка')
axes[1].set_xlabel('Эпоха')
axes[1].set_ylabel('Ошибка')
axes[1].set_title('Динамика ошибки (Baseline, без аугментации)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('baseline_plots.png', dpi=150)
plt.show()

print("Графики сохранены как 'baseline_plots.png'")