# 문자 인식 시스템 - 실습 문제 1단계 (exer1)

FastAPI와 PyTorch를 사용한 숫자 인식 웹 애플리케이션을 **1단계: 기본 모델 구축**하는 실습 문제입니다.

## 학습 목표

기본적인 CNN 모델을 구축하고 이해합니다:
- 간단한 컨볼루션 레이어 (conv1, conv2)
- MaxPooling 레이어
- 완전 연결 레이어 (fc1, fc2)
- **목표 정확도**: 95% 이상

## 파일 구조

```
exer1/
├── model.py          # 모델 정의 (TODO 포함)
├── train.py          # 학습 스크립트 (TODO 포함)
├── app.py            # FastAPI 애플리케이션 (TODO 포함)
├── templates/        # HTML 템플릿
│   └── index.html
├── static/           # 정적 파일
│   ├── style.css
│   └── script.js
├── requirements.txt  # 필요한 패키지 목록
└── README.md         # 이 파일
```

## 실습 방법

### 1. 모델 구축 (`model.py`)

**TODO 1-3**: 기본 CNN 모델 구조 구현
- TODO 1: 첫 번째 컨볼루션 블록 (conv1, pool1)
- TODO 2: 두 번째 컨볼루션 블록 (conv2, pool2)
- TODO 3: 완전 연결 레이어 (fc1, fc2)
- TODO 4: forward 메서드 (기본 버전)

**힌트**: `solution1/model.py` 참고

### 2. 학습 스크립트 구현 (`train.py`)

**TODO 1-12**: 모델 학습 로직 구현
- 디바이스 설정
- 데이터 로드
- 모델 초기화
- 학습 루프
- 모델 저장

**힌트**: `solution1/train.py` 참고

### 3. 웹 애플리케이션 구현 (`app.py`)

**TODO 1-3**: FastAPI 애플리케이션 구현
- 모델 로드
- 이미지 전처리
- 예측 엔드포인트

**힌트**: `solution1/app.py` 참고

### 4. 모델 학습

```bash
python train.py
```

- epochs=5 권장
- solution1 수준의 정확도 달성 목표 (95% 이상)

### 5. 서버 실행

```bash
python app.py
```

브라우저에서 `http://localhost:8000` 접속

## 체크리스트

- [ ] `model.py`의 TODO 1-4 구현
- [ ] `train.py`의 TODO 1-12 구현
- [ ] `app.py`의 TODO 1-3 구현
- [ ] 모델 학습 성공 (정확도 95% 이상)
- [ ] 웹 애플리케이션 정상 작동

## 참고 자료

- **solution1/**: 기본 모델의 완성된 예제
- 막히면 `solution1` 폴더를 참고하세요

## 다음 단계

1단계를 완료한 후, **exer2** 폴더로 이동하여 2단계(발전된 모델로 개선)를 진행하세요.

## 문제 해결

### 모델이 로드되지 않습니다
- `train.py`를 먼저 실행하여 모델을 학습하세요
- `models/model.pth` 파일이 생성되었는지 확인하세요

### 정확도가 낮습니다
- 더 많은 에포크로 학습해보세요
- 학습률을 조정해보세요 (0.0001 ~ 0.01)
- `solution1`을 참고하여 구현을 확인하세요

### 학습이 너무 느립니다
- GPU를 사용하고 있는지 확인하세요 (MPS for Mac, CUDA for NVIDIA)
- 배치 크기를 늘려보세요
