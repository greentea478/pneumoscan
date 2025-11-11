import streamlit as st
import google.generativeai as genai
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from PIL import Image
import numpy as np
import os

# --- 1. API 키 설정 (앱 실행 시 가장 먼저) ---
try:
    GOOGLE_API_KEY = st.secrets['GOOGLE_API_KEY']
    genai.configure(api_key=GOOGLE_API_KEY)
    st.sidebar.success("Google Gemini API 키 로드 성공!")
except Exception as e:
    st.sidebar.error("st.secrets에서 GOOGLE_API_KEY를 찾을 수 없습니다.")
    st.sidebar.error("secrets.toml 파일을 확인하세요.")
    st.stop() # API 키 없으면 앱 중단


# --- 2. 모델 로드 (캐싱 사용) ---
@st.cache_resource
def load_resnet_model():
    """ResNet 모델을 로드하는 함수"""
    model_path = 'pneumonia_model_resnet50_v1.keras' 
    if not os.path.exists(model_path):
        st.error(f"모델 파일({model_path})을 찾을 수 없습니다.")
        st.error("app.py와 같은 폴더에 모델 파일이 있는지 확인하세요.")
        st.stop()
    model = load_model(model_path)
    return model

@st.cache_resource
def load_gemini_model():
    """Gemini 모델을 로드하는 함수"""
    
    # ★[수정]★
    # 'v1beta' 오류는 오래된 google-generativeai 라이브러리가
    # 'gemini-1.5-flash' 모델을 인식하지 못해 발생합니다.
    #
    # [해결책 1 - 권장]
    # 터미널에서 라이브러리를 최신화한 후 'gemini-1.5-flash'를 사용하세요.
    # C:\...> pip install --upgrade google-generativeai
    # model = genai.GenerativeModel('gemini-1.5-flash') 
    #
    # [해결책 2 - 임시]
    # 현재 라이브러리(v1beta)와 호환되는 'gemini-pro'를 사용합니다.
    # (단, 'gemini-pro'는 이미지 입력을 받지 못할 수 있습니다. 
    #  만약 이미지 입력 시 오류가 나면 'gemini-pro-vision'을 사용하세요.)
    
    # 'gemini-pro-vision'은 이미지와 텍스트를 함께 처리할 수 있습니다.
    model = genai.GenerativeModel('gemini-2.5-flash')
    
    # 만약 'gemini-pro-vision'도 v1beta 오류가 난다면, 
    # 이는 라이브러리가 매우 오래되었음을 의미하므로 반드시 업데이트해야 합니다.
    
    return model

# 모델 로드 실행
try:
    model_resnet = load_resnet_model()
    model_gemini = load_gemini_model()
    st.sidebar.success("AI 모델 2개 로드 완료!")
except Exception as e:
    st.error(f"모델 로드 중 오류 발생: {e}")
    st.stop()


# --- 3. Streamlit UI 구성 ---

st.title("🫁 흉부 X-ray 폐렴 진단 AI")
st.write("진단할 흉부 X-ray 이미지를 업로드하세요.")

# 파일 업로더
uploaded_file = st.file_uploader("이미지 선택...", type=["jpeg", "jpg", "png"])

# --- 4. 메인 로직 (파일이 업로드되었을 때 실행) ---
if uploaded_file is not None:
    
    # --- 4A. ResNet (1차) 예측 ---
    
    st.write(f"**파일명:** {uploaded_file.name}")
    image = Image.open(uploaded_file)
    
    st.image(image, caption='업로드된 이미지', use_column_width=True)
    
    with st.spinner("1차 AI (ResNet)가 진단 중입니다..."):
        # 이미지 전처리 (Colab 코드와 동일하게)
        img_resized = image.resize((224, 224))
        img_array = np.array(img_resized)
        
        if img_array.ndim == 2: # 흑백 이미지를 3채널로
            img_array = np.stack((img_array,) * 3, axis=-1)
        
        # ★[수정]★ PNG 이미지의 4번째 채널(Alpha) 제거
        if img_array.shape[-1] == 4:
            img_array = img_array[..., :3]
            
        img_array = img_array / 255.0 # Rescale
        img_batch = np.expand_dims(img_array, axis=0) # 배치 차원 추가

        # 1차 예측 실행
        prediction = model_resnet.predict(img_batch)
        
        st.subheader("✅ 1차 AI 모델 진단 결과")
        
        if prediction[0][0] > 0.5:
            prediction_text = f"폐렴(PNEUMONIA)일 확률 {prediction[0][0]*100:.2f}%"
            st.error(prediction_text)
        else:
            prediction_text = f"정상(NORMAL)일 확률 {(1-prediction[0][0])*100:.2f}%"
            st.success(prediction_text)
            
        st.caption(f"Raw 예측값: {prediction[0]}")

    st.write("---")

    # --- 4B. Gemini (2차) 예측 ---
    
    with st.spinner("2차 AI (Gemini)가 추가 소견을 작성 중입니다..."):
        
        prompt_list = [
            "다음은 흉부 X-ray 이미지와 '1차 AI 모델'의 판독 결과입니다.",
            f"1차 AI 모델 판독 결과: {prediction_text}",
            "당신은 1차 결과를 검증하는 '2차 AI 모델'입니다.",
            "1. 이 이미지에서 '1차 AI 모델'의 판독 결과를 '지지'하거나 '반박'할 수 있는 '시각적 증거' (예: 폐 경화, 흐릿한 음영, 또는 정상적인 폐야)는 무엇인가요?",
            "2. 그 시각적 증거는 이미지의 '어느 위치'에서 관찰됩니까? (예: 오른쪽 폐 하단)",
            "3. 위 1, 2번을 바탕으로 최종 요약 소견을 2~3줄로 설명해주세요."
        ]

        try:
            # ★[수정]★ PIL Image 객체를 바로 전달합니다.
            # 'gemini-pro-vision'은 PIL Image 객체를 직접 처리할 수 있습니다.
            response = model_gemini.generate_content([image, *prompt_list]) 

            st.subheader("💬 2차 AI 모델 (Gemini) 추가 소견")
            st.markdown(response.text)

        except Exception as e:
            st.error("★[오류]★ Gemini API 호출에 실패했습니다.")
            st.error(e)
            st.warning("터미널에서 'pip install --upgrade google-generativeai'를 실행하여 라이브러리를 최신 버전으로 업데이트해 보세요.")

else:
    st.info("진단할 이미지를 업로드해주세요.")

# --- 5. Colab 잔재 코드 삭제 ---
# (주석 유지)
