"""
FastAPI를 사용한 문자 인식 웹 애플리케이션

2단계: 발전된 모델로 개선 (solution2 수준)

참고: 1단계 기본 모델은 이미 완성되었다고 가정합니다.
이제 발전된 모델을 사용합니다.

TODO: 아래 함수들을 구현하세요.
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

app = FastAPI(title="문자 인식 시스템")

# 템플릿 및 정적 파일 설정
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# TODO 1: 모델 로드
# - device 설정 (CUDA > MPS > CPU 순서로 우선순위)
#   if torch.cuda.is_available():
#       device = 'cuda'
#   elif torch.backends.mps.is_available():
#       device = 'mps'
#   else:
#       device = 'cpu'
# - model_path 설정 ('models/model.pth')
# - 모델 파일이 존재하는지 확인
# - 존재하면 load_model 함수를 사용하여 모델 로드
# - 존재하지 않으면 경고 메시지 출력하고 model = None 설정
# 힌트: solution2/app.py 참고
# device = ...
# model_path = ...
# if os.path.exists(model_path):
#     model = load_model(model_path, device=device)
# else:
#     print(f"경고: {model_path} 파일이 없습니다. train.py를 먼저 실행하여 모델을 학습하세요.")
#     model = None


def preprocess_image(image_data: str):
    """
    Base64로 인코딩된 이미지를 전처리하여 모델 입력 형태로 변환합니다.
    
    TODO 2: 이미지 전처리 함수를 구현하세요
    - Base64 디코딩 (", "로 split하여 두 번째 부분만 사용)
    - base64.b64decode로 디코딩
    - io.BytesIO를 사용하여 PIL Image로 변환
    - convert('L')로 그레이스케일 변환
    - resize((28, 28))로 크기 조정
    - np.array로 NumPy 배열 변환
    - 이미지 반전 (255 - img_array) - 배경을 검은색, 글자를 흰색으로
    - 정규화 (0-1 범위로 변환 후 float32)
    - MNIST 정규화 파라미터 적용 ((img_array - 0.1307) / 0.3081)
    - torch.from_numpy로 텐서 변환
    - unsqueeze(0).unsqueeze(0)로 (1, 1, 28, 28) 형태로 변환
    - 텐서 반환
    힌트: solution2/app.py 참고
    """
    # TODO: Base64 디코딩
    # image_data = image_data.split(',')[1]
    # image_bytes = base64.b64decode(image_data)
    
    # TODO: PIL Image로 변환 및 전처리
    # image = Image.open(io.BytesIO(image_bytes))
    # image = image.convert('L')
    # image = image.resize((28, 28), Image.LANCZOS)
    
    # TODO: NumPy 배열로 변환 및 정규화
    # img_array = np.array(image)
    # img_array = 255 - img_array
    # img_array = img_array.astype(np.float32) / 255.0
    # img_array = (img_array - 0.1307) / 0.3081
    
    # TODO: 텐서로 변환
    # img_tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)
    
    # TODO: 텐서 반환
    pass


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """메인 페이지를 렌더링합니다."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict")
async def predict_digit(request: Request, image: str = Form(...)):
    """
    업로드된 이미지에서 숫자를 인식합니다.
    
    TODO 3: 예측 엔드포인트를 구현하세요
    - model이 None인지 확인하고, None이면 에러 메시지 반환
    - try-except 블록 사용
    - preprocess_image 함수를 사용하여 이미지 전처리
    - predict 함수를 사용하여 예측 수행
    - 결과를 딕셔너리 형태로 반환:
      {
          "prediction": int(predicted_digit),
          "confidence": float(confidence),
          "error": None
      }
    - 예외 발생 시 에러 메시지 반환
    힌트: solution2/app.py 참고
    """
    # TODO: 모델 확인
    # if model is None:
    #     return {
    #         "error": "모델이 로드되지 않았습니다. train.py를 먼저 실행하세요.",
    #         "prediction": None,
    #         "confidence": 0.0
    #     }
    
    # TODO: 예측 수행
    # try:
    #     img_tensor = preprocess_image(image)
    #     predicted_digit, confidence = predict(model, img_tensor, device=device)
    #     return {
    #         "prediction": int(predicted_digit),
    #         "confidence": float(confidence),
    #         "error": None
    #     }
    # except Exception as e:
    #     return {
    #         "error": f"예측 중 오류 발생: {str(e)}",
    #         "prediction": None,
    #         "confidence": 0.0
    #     }
    pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
