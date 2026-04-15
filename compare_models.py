import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = "merged_dataset"
IMG_SIZE = (128, 128)
BATCH_SIZE = 64

print("="*60)
print("СРАВНЕНИЕ BASELINE И FINE-TUNING")
print("="*60)

print("\nЗагрузка валидационных данных...")

val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

val_gen = val_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

y_true = val_gen.classes
class_names = ['Свежий', 'Сомнительный', 'Гнилой']

print("\nЗагрузка моделей...")

if not os.path.exists('baseline_model.h5'):
    print("Ошибка: baseline_model.h5 не найден")
    exit()

if not os.path.exists('best_model.h5'):
    print("Ошибка: best_model.h5 не найден")
    exit()

baseline_model = tf.keras.models.load_model('baseline_model.h5')
finetune_model = tf.keras.models.load_model('best_model.h5')

print("Модели загружены")

print("\nПредсказания для baseline модели...")
y_pred_baseline = np.argmax(baseline_model.predict(val_gen, verbose=0), axis=1)

print("Предсказания для fine-tuning модели...")
val_gen.reset()
y_pred_finetune = np.argmax(finetune_model.predict(val_gen, verbose=0), axis=1)

print("\nСбор метрик...")

report_baseline = classification_report(y_true, y_pred_baseline, target_names=class_names, output_dict=True)
report_finetune = classification_report(y_true, y_pred_finetune, target_names=class_names, output_dict=True)

print("\n" + "="*80)
print("ТАБЛИЦА СРАВНЕНИЯ")
print("="*80)

print(f"\n{'Метрика':<25} {'Baseline':<15} {'Fine-tuning':<15} {'Изменение':<15}")
print("-"*80)

for metric in ['precision', 'recall', 'f1-score']:
    baseline_macro = report_baseline['macro avg'][metric]
    finetune_macro = report_finetune['macro avg'][metric]
    diff = finetune_macro - baseline_macro
    print(f"{metric.upper()} (macro avg): {baseline_macro:.2%}        {finetune_macro:.2%}        {diff:+.2%}")

print("-"*80)

baseline_acc = report_baseline['accuracy']
finetune_acc = report_finetune['accuracy']
print(f"{'Accuracy':<25} {baseline_acc:.2%}        {finetune_acc:.2%}        {finetune_acc - baseline_acc:+.2%}")
print("-"*80)

print("\n" + "="*80)
print("F1-SCORE ПО КЛАССАМ")
print("="*80)

print(f"\n{'Класс':<15} {'Baseline':<15} {'Fine-tuning':<15} {'Изменение':<15}")
print("-"*80)

for cls in class_names:
    baseline_f1 = report_baseline[cls]['f1-score']
    finetune_f1 = report_finetune[cls]['f1-score']
    diff = finetune_f1 - baseline_f1
    print(f"{cls:<15} {baseline_f1:.2%}        {finetune_f1:.2%}        {diff:+.2%}")

print("-"*80)

with open('comparison_report.txt', 'w', encoding='utf-8') as f:
    f.write("СРАВНЕНИЕ BASELINE И FINE-TUNING\n")
    f.write("="*60 + "\n\n")
    
    f.write("ТАБЛИЦА 1. Сравнение метрик\n")
    f.write("-"*80 + "\n")
    f.write(f"{'Метрика':<25} {'Baseline':<15} {'Fine-tuning':<15} {'Изменение':<15}\n")
    f.write("-"*80 + "\n")
    
    for metric in ['precision', 'recall', 'f1-score']:
        baseline_macro = report_baseline['macro avg'][metric]
        finetune_macro = report_finetune['macro avg'][metric]
        diff = finetune_macro - baseline_macro
        f.write(f"{metric.upper()} (macro avg): {baseline_macro:.2%}        {finetune_macro:.2%}        {diff:+.2%}\n")
    
    f.write(f"Accuracy: {baseline_acc:.2%}        {finetune_acc:.2%}        {finetune_acc - baseline_acc:+.2%}\n")
    
    f.write("\n\nТАБЛИЦА 2. F1-score по классам\n")
    f.write("-"*80 + "\n")
    f.write(f"{'Класс':<15} {'Baseline':<15} {'Fine-tuning':<15} {'Изменение':<15}\n")
    f.write("-"*80 + "\n")
    
    for cls in class_names:
        baseline_f1 = report_baseline[cls]['f1-score']
        finetune_f1 = report_finetune[cls]['f1-score']
        diff = finetune_f1 - baseline_f1
        f.write(f"{cls:<15} {baseline_f1:.2%}        {finetune_f1:.2%}        {diff:+.2%}\n")

print("\nТаблицы сохранены в 'comparison_report.txt'")

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(class_names))
width = 0.35

baseline_f1 = [report_baseline[cls]['f1-score'] for cls in class_names]
finetune_f1 = [report_finetune[cls]['f1-score'] for cls in class_names]

bars1 = ax.bar(x - width/2, baseline_f1, width, label='Baseline (5 эпох, без весов)', color='steelblue')
bars2 = ax.bar(x + width/2, finetune_f1, width, label='Fine-tuning (5 эпох, с весами, аугментация)', color='darkorange')

ax.set_ylabel('F1-score')
ax.set_title('Сравнение F1-score по классам')
ax.set_xticks(x)
ax.set_xticklabels(class_names)
ax.legend()
ax.set_ylim(0, 1)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f'{bar.get_height():.0%}', ha='center', fontsize=9)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f'{bar.get_height():.0%}', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('comparison_f1.png', dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(8, 6))

metrics = ['Precision', 'Recall', 'F1-score', 'Accuracy']
baseline_avg = [
    report_baseline['macro avg']['precision'],
    report_baseline['macro avg']['recall'],
    report_baseline['macro avg']['f1-score'],
    baseline_acc
]
finetune_avg = [
    report_finetune['macro avg']['precision'],
    report_finetune['macro avg']['recall'],
    report_finetune['macro avg']['f1-score'],
    finetune_acc
]

x = np.arange(len(metrics))
width = 0.35

bars1 = ax.bar(x - width/2, baseline_avg, width, label='Baseline (5 эпох, без весов)', color='steelblue')
bars2 = ax.bar(x + width/2, finetune_avg, width, label='Fine-tuning (5 эпох, с весами, аугментация)', color='darkorange')

ax.set_ylabel('Значение')
ax.set_title('Сравнение моделей: Macro average метрики')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()
ax.set_ylim(0, 1)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f'{bar.get_height():.0%}', ha='center', fontsize=9)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f'{bar.get_height():.0%}', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('comparison_macro.png', dpi=150)
plt.show()

print("\nГрафики сохранены:")
print("  - comparison_f1.png")
print("  - comparison_macro.png")