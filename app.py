"""
FastAPI를 사용한 문자 인식 웹 애플리케이션 (단순화 버전)
"""
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import torch
import torchvision.transforms as transforms
from PIL import Image
import io
import base64
import numpy as np
from model import load_model, predict
import os

app = FastAPI(title="문자 인식 시스템 (단순화 버전)")

# 템플릿 및 정적 파일 설정
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# 모델 로드
# 디바이스 설정 (CUDA > MPS > CPU 순서로 우선순위)
if torch.cuda.is_available():
    device = 'cuda'
elif torch.backends.mps.is_available():
    device = 'mps'
else:
    device = 'cpu'
model_path = 'models/model.pth'

# 모델이 없으면 경고 메시지
if not os.path.exists(model_path):
    print(f"경고: {model_path} 파일이 없습니다. train.py를 먼저 실행하여 모델을 학습하세요.")
    model = None
else:
    model = load_model(model_path, device=device)
    print(f"모델이 로드되었습니다. 디바이스: {device}")


def preprocess_image(image_data: str):
    """
    Base64로 인코딩된 이미지를 전처리하여 모델 입력 형태로 변환합니다.
    """
    # Base64 디코딩
    image_data = image_data.split(',')[1]  # "data:image/png;base64," 부분 제거
    image_bytes = base64.b64decode(image_data)
    
    # PIL Image로 변환
    image = Image.open(io.BytesIO(image_bytes))
    
    # 그레이스케일로 변환
    image = image.convert('L')
    
    # 28x28로 리사이즈 (MNIST 크기에 맞춤)
    image = image.resize((28, 28), Image.LANCZOS)
    
    # NumPy 배열로 변환
    img_array = np.array(image)
    
    # 배경을 검은색, 글자를 흰색으로 반전 (MNIST 스타일)
    img_array = 255 - img_array
    
    # 정규화 (0-1 범위)
    img_array = img_array.astype(np.float32) / 255.0
    
    # MNIST 정규화 파라미터 적용
    img_array = (img_array - 0.1307) / 0.3081
    
    # 텐서로 변환 (1, 1, 28, 28) 형태
    img_tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)
    
    return img_tensor


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """메인 페이지를 렌더링합니다."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict")
async def predict_digit(request: Request, image: str = Form(...)):
    """
    업로드된 이미지에서 숫자를 인식합니다.
    """
    if model is None:
        return {
            "error": "모델이 로드되지 않았습니다. train.py를 먼저 실행하세요.",
            "prediction": None,
            "confidence": 0.0
        }
    
    try:
        # 이미지 전처리
        img_tensor = preprocess_image(image)
        
        # 예측 수행
        predicted_digit, confidence = predict(model, img_tensor, device=device)
        
        return {
            "prediction": int(predicted_digit),
            "confidence": float(confidence),
            "error": None
        }
    except Exception as e:
        return {
            "error": f"예측 중 오류 발생: {str(e)}",
            "prediction": None,
            "confidence": 0.0
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)


