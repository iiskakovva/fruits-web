# Определитель свежести фруктов

Веб-приложение для определения свежести фруктов по фотографии на основе нейросети MobileNetV2.

## Авторы

Искакова Д.И., Лоза М.Е.  
Группа АПИб-22-3

## Скачивание модели

Модель `best_model.h5` не загружена на GitHub из-за ограничения на размер файлов.

Скачайте модель по ссылке: [(https://drive.google.com/drive/folders/1lYBl-q74aaQs5kDH0td8rwLup54O6_vN?usp=drive_link)]

После скачивания поместите файл `best_model.h5` в корневую папку проекта.

## Установка и запуск

1. Создать виртуальное окружение:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```

2. Установить зависимости:
   ```
   pip install -r requirements.txt
   ```

3. Запустить обучение:
   ```
   python baseline_only.py
   python fine_tuning.py
   python compare_models.py
   ```

4. Запустить веб-приложение:
   ```
   streamlit run app.py
   ```

## Структура проекта

- `baseline_only.py` — обучение baseline модели (5 эпох)
- `fine_tuning.py` — дообучение fine-tuning (4 эпохи)
- `compare_models.py` — сравнение моделей
- `app.py` — веб-приложение на Streamlit
- `requirements.txt` — зависимости Python
- `.gitignore` — игнорируемые файлы

## Технологии

- Python 3.10
- TensorFlow / Keras
- MobileNetV2
- Streamlit
- NumPy, Pillow, Matplotlib, Seaborn

## Планы развития

- Расширение датасета
- Мобильное приложение на TensorFlow Lite
- REST API
- Поддержка других языков
```
