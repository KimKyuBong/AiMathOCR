# 문자 인식 시스템 - FastAPI & PyTorch 실습

FastAPI와 PyTorch를 사용한 숫자 인식 웹 애플리케이션을 단계별로 학습하는 프로젝트입니다.

## 프로젝트 구조

이 프로젝트는 **단계별 학습**을 위한 구조로 설계되었습니다:

```
AiMathOCR/
├── solution1/          # 기본 모델 (1단계) - 완성된 예제
│   ├── model.py        # 단순한 CNN 모델
│   ├── train.py        # 학습 스크립트 (epochs=5)
│   ├── app.py          # FastAPI 애플리케이션
│   └── README.md
│
├── solution2/          # 발전된 모델 (2단계) - 완성된 예제
│   ├── model.py        # 개선된 CNN 모델 (BatchNorm, Dropout 등)
│   ├── train.py        # 학습 스크립트 (epochs=10)
│   ├── app.py          # FastAPI 애플리케이션
│   └── README.md
│
├── exer1/              # 실습 문제 1단계 - 기본 모델 구축
│   ├── model.py        # TODO가 포함된 모델 (학생들이 구현)
│   ├── train.py        # TODO가 포함된 학습 스크립트
│   ├── app.py          # TODO가 포함된 FastAPI 애플리케이션
│   └── README.md
│
└── exer2/              # 실습 문제 2단계 - 발전된 모델로 개선
    ├── model.py        # TODO가 포함된 모델 (학생들이 구현)
    ├── train.py        # TODO가 포함된 학습 스크립트
    ├── app.py          # TODO가 포함된 FastAPI 애플리케이션
    └── README.md
```

## 학습 순서

### 1단계: 기본 모델 구축 (solution1 / exer1)

**목표**: 간단한 CNN 모델을 구축하고 이해하기

**특징**:
- 간단한 컨볼루션 레이어 (conv1, conv2)
- MaxPooling 레이어
- 완전 연결 레이어
- **정확도**: 95% 이상

**학습 내용**:
- CNN의 기본 구조 이해
- 컨볼루션과 풀링의 역할
- 완전 연결 레이어의 역할

### 2단계: 발전된 모델로 개선 (solution2 / exer2)

**목표**: 기본 모델을 개선하여 성능 향상시키기

**개선 사항**:
- BatchNorm 추가 (학습 안정화)
- Dropout 추가 (과적합 방지)
- 필터 개수 증가 (더 많은 특징 추출)
- 더 깊은 구조 (각 블록에 2개의 컨볼루션 레이어)
- FC 레이어 크기 증가
- **정확도**: 98% 이상

**학습 내용**:
- 정규화 기법 (BatchNorm, Dropout)
- 모델 깊이의 영향
- 필터 개수의 영향

## 빠른 시작

### 1. 기본 모델 실행 (solution1)

```bash
cd solution1
pip install -r requirements.txt
python train.py    # 모델 학습 (약 5-10분)
python app.py      # 서버 실행 (포트 8002)
```

브라우저에서 `http://localhost:8002` 접속

### 2. 발전된 모델 실행 (solution2)

```bash
cd solution2
pip install -r requirements.txt
python train.py    # 모델 학습 (약 10-30분)
python app.py      # 서버 실행 (포트 8001)
```

브라우저에서 `http://localhost:8001` 접속

### 3. 실습 문제 풀기

#### 1단계: 기본 모델 구축 (exer1)

```bash
cd exer1
pip install -r requirements.txt
# TODO를 하나씩 구현하면서 학습
python train.py
python app.py
```

#### 2단계: 발전된 모델로 개선 (exer2)

```bash
cd exer2
pip install -r requirements.txt
# TODO를 하나씩 구현하면서 학습
python train.py
python app.py
```

## 모델 비교

| 항목 | solution1 (기본) | solution2 (발전) |
|------|------------------|------------------|
| **컨볼루션 레이어** | 2개 | 4개 |
| **필터 개수** | 16 → 32 | 32 → 64 |
| **FC 레이어 크기** | 64 | 128 |
| **BatchNorm** | ❌ | ✅ |
| **Dropout** | ❌ | ✅ |
| **파라미터 수** | 약 50만 개 | 약 200만 개 |
| **학습 시간** | 약 5-10분 | 약 10-30분 |
| **정확도** | 95% 이상 | 98% 이상 |

## 데이터셋

이 프로젝트는 **MNIST 데이터셋**을 사용합니다.

- **별도 다운로드 불필요**: `train.py` 실행 시 자동 다운로드
- **크기**: 약 60MB
- **구성**: 70,000개 손글씨 숫자 이미지 (학습용 60,000개, 테스트용 10,000개)

## 기술 스택

- **FastAPI**: 웹 프레임워크
- **PyTorch**: 딥러닝 프레임워크
- **Jinja2**: HTML 템플릿 엔진
- **MNIST**: 손글씨 숫자 데이터셋
- **uvicorn**: ASGI 웹 서버

## 실습 가이드

### exer1 폴더 사용법 (1단계)

1. **`model.py`** 파일을 열고 TODO 1-4를 하나씩 구현
2. **`train.py`** 파일을 열고 학습 로직 구현
3. **`app.py`** 파일을 열고 웹 애플리케이션 구현
4. 막히면 `solution1` 폴더를 참고

### exer2 폴더 사용법 (2단계)

1. **exer1을 먼저 완료**해야 합니다
2. **`model.py`** 파일을 열고 TODO 1-6를 하나씩 구현
3. **`train.py`** 파일을 열고 학습 로직 구현
4. **`app.py`** 파일을 열고 웹 애플리케이션 구현
5. 막히면 `solution2` 폴더를 참고

### 체크리스트

#### 1단계 (기본 모델)
- [ ] `exer1/model.py`의 TODO 1-4 구현
- [ ] `exer1/train.py`의 TODO 1-12 구현
- [ ] `exer1/app.py`의 TODO 1-3 구현
- [ ] 정확도 95% 이상 달성

#### 2단계 (발전된 모델)
- [ ] `exer2/model.py`의 TODO 1-6 구현
- [ ] `exer2/train.py`의 TODO 1-12 구현
- [ ] `exer2/app.py`의 TODO 1-3 구현
- [ ] 정확도 98% 이상 달성

## 문제 해결

### 모델이 로드되지 않습니다
- `train.py`를 먼저 실행하여 모델을 학습하세요
- `models/model.pth` 파일이 생성되었는지 확인하세요

### 정확도가 낮습니다
- 더 많은 에포크로 학습해보세요
- 학습률을 조정해보세요
- solution1 또는 solution2를 참고하세요

### 학습이 너무 느립니다
- GPU를 사용하고 있는지 확인하세요 (MPS for Mac, CUDA for NVIDIA)
- 배치 크기를 늘려보세요

## 다음 단계

실습을 완료한 후:
1. 하이퍼파라미터 튜닝
2. 데이터 증강(Data Augmentation) 추가
3. 다른 아키텍처 실험
4. 다른 데이터셋으로 확장

## 라이선스

이 프로젝트는 교육 목적으로 만들어졌습니다.
