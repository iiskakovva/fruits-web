import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

st.set_page_config(
    page_title="Определитель свежести фруктов",
    page_icon="🍎",
    layout="centered"
)

@st.cache_resource
def load_model():
    if os.path.exists('best_model.h5'):
        return tf.keras.models.load_model('best_model.h5')
    else:
        st.error("Модель не найдена! Сначала обучите модель.")
        return None

def main():
    st.title("🍎 Определитель свежести фруктов 🍌")
    st.markdown("""
    ### Загрузите фото фрукта, и нейросеть определит:
    
    - **✅ Свежий** — фрукт хорошего качества
    - **⚠️ Сомнительный** — начинает портиться  
    - **❌ Гнилой** — испорчен, есть нельзя
    """)
    
    model = load_model()
    if model is None:
        st.stop()
    
    st.markdown("---")
    
    # ============================================================
    # ДВЕ ВКЛАДКИ (TABS) - ЛУЧШЕЕ РЕШЕНИЕ
    # ============================================================
    
    tab1, tab2 = st.tabs(["📁 ЗАГРУЗИТЬ ФАЙЛ", "📸 СДЕЛАТЬ ФОТО"])
    
    image = None
    
    # Вкладка 1: Загрузка файла
    with tab1:
        uploaded_file = st.file_uploader(
            "Выберите фотографию фрукта",
            type=["jpg", "jpeg", "png"],
            key="file_uploader"
        )
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
    
    # Вкладка 2: Камера
    with tab2:
        st.info("📷 Наведите камеру на фрукт и нажмите кнопку")
        camera_photo = st.camera_input(
            "Сфотографируйте фрукт",
            key="camera_input"
        )
        if camera_photo is not None:
            image = Image.open(camera_photo)
    
    # ============================================================
    # АНАЛИЗ ИЗОБРАЖЕНИЯ
    # ============================================================
    
    if image is not None:
        st.markdown("---")
        st.subheader("🔍 Результат анализа")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(image, caption="Ваше фото", use_container_width=True)
        
        with col2:
            with st.spinner("Анализируем фрукт..."):
                # Подготовка изображения
                img_resized = image.resize((128, 128))
                
                # Конвертируем в RGB (если есть альфа-канал)
                if img_resized.mode == 'RGBA':
                    img_resized = img_resized.convert('RGB')
                
                img_array = np.array(img_resized) / 255.0
                img_array = np.expand_dims(img_array, axis=0)
                
                # Предсказание
                predictions = model.predict(img_array)[0]
                class_idx = np.argmax(predictions)
                confidence = predictions[class_idx]
                
                # Результаты
                if class_idx == 0:
                    st.success(f"### ✅ СВЕЖИЙ")
                    st.write("Фрукт свежий и пригоден к употреблению!")
                elif class_idx == 1:
                    st.warning(f"### ⚠️ СОМНИТЕЛЬНЫЙ")
                    st.write("Фрукт начинает портиться, лучше проверить перед едой!")
                else:
                    st.error(f"### ❌ ГНИЛОЙ")
                    st.write("Фрукт испорчен, употреблять опасно!")
                
                st.write(f"**Уверенность:** {confidence:.1%}")
                
                st.write("---")
                st.write("**📊 Детальный анализ:**")
                st.write(f"- 🟢 Свежий: {predictions[0]:.1%}")
                st.write(f"- 🟡 Сомнительный: {predictions[1]:.1%}")
                st.write(f"- 🔴 Гнилой: {predictions[2]:.1%}")
                
                # Совет при низкой уверенности
                if confidence < 0.6:
                    st.info("💡 **Совет:** Сфотографируйте фрукт при лучшем освещении")

if __name__ == "__main__":
    main()