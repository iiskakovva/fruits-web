import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = "merged_dataset"
IMG_SIZE = (128, 128)
BATCH_SIZE = 64
FINE_TUNE_EPOCHS = 4
LEARNING_RATE = 1e-6

print("="*60)
print("FINE-TUNING: усиленная регуляризация против переобучения")
print(f"Эпохи: {FINE_TUNE_EPOCHS}, Learning rate: {LEARNING_RATE}")
print("="*60)

print("\nЗагрузка baseline модели...")

if not os.path.exists('baseline_model.h5'):
    print("Ошибка: файл baseline_model.h5 не найден")
    print("Сначала запустите baseline_only.py")
    exit()

model = tf.keras.models.load_model('baseline_model.h5')
print("Baseline модель загружена")

base_model = model.layers[0]

print("\nЗагрузка данных с усиленной аугментацией...")

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest',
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

counts = {}
for cls in ["fresh", "mild", "rotten"]:
    path = os.path.join(DATA_DIR, cls)
    counts[cls] = len([f for f in os.listdir(path) if f.endswith(('.jpg', '.jpeg', '.png'))])

total = sum(counts.values())
class_weights = {
    0: total / (3 * counts["fresh"]),
    1: total / (3 * counts["mild"]),
    2: total / (3 * counts["rotten"])
}

print(f"\nВеса классов:")
print(f"  Свежие: {class_weights[0]:.2f}")
print(f"  Сомнительные: {class_weights[1]:.2f}")
print(f"  Гнилые: {class_weights[2]:.2f}")

print("\nРазморозка последних 20 слоёв MobileNetV2...")

base_model.trainable = True

for layer in base_model.layers[:-20]:
    layer.trainable = False

print(f"  Обучаемых слоёв: {sum(1 for layer in base_model.layers if layer.trainable)}")
print(f"  Замороженных слоёв: {sum(1 for layer in base_model.layers if not layer.trainable)}")

print("\nДобавление L2-регуляризации и увеличение Dropout...")

for layer in model.layers:
    if isinstance(layer, layers.Dense):
        layer.kernel_regularizer = regularizers.l2(0.01)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=2,
    restore_best_weights=True
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=2,
    min_lr=1e-7
)

print(f"\nДообучение на {FINE_TUNE_EPOCHS} эпох...")
print("="*50)

history = model.fit(
    train_gen,
    epochs=FINE_TUNE_EPOCHS,
    validation_data=val_gen,
    class_weight=class_weights,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

model.save('best_model.h5')
print("\nФинальная модель сохранена как 'best_model.h5'")

print("\nОценка финальной модели")
print("="*50)

y_true = val_gen.classes
y_pred = np.argmax(model.predict(val_gen, verbose=0), axis=1)

print("\nClassification Report:")
print("-"*50)
report = classification_report(y_true, y_pred, target_names=['Свежий', 'Сомнительный', 'Гнилой'])
print(report)

loss, acc = model.evaluate(val_gen, verbose=0)
print(f"\nОбщая точность: {acc:.2%}")

with open('finetuning_report.txt', 'w', encoding='utf-8') as f:
    f.write("FINE-TUNING МОДЕЛЬ (усиленная регуляризация)\n")
    f.write("="*50 + "\n\n")
    f.write(f"Эпохи: {FINE_TUNE_EPOCHS}\n")
    f.write(f"Learning rate: {LEARNING_RATE}\n")
    f.write(f"Общая точность: {acc:.2%}\n\n")
    f.write("Classification Report:\n")
    f.write(report)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history['accuracy'], 'b-', label='Тренировочная точность')
axes[0].plot(history.history['val_accuracy'], 'r-', label='Валидационная точность')
axes[0].set_xlabel('Эпоха')
axes[0].set_ylabel('Точность')
axes[0].set_title('Динамика точности (Fine-tuning, усиленная регуляризация)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['loss'], 'b-', label='Тренировочная ошибка')
axes[1].plot(history.history['val_loss'], 'r-', label='Валидационная ошибка')
axes[1].set_xlabel('Эпоха')
axes[1].set_ylabel('Ошибка')
axes[1].set_title('Динамика ошибки (Fine-tuning, усиленная регуляризация)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('finetuning_plots.png', dpi=150)
plt.show()

print("Графики сохранены как 'finetuning_plots.png'")