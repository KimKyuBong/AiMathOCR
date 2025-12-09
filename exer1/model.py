"""
문자 인식을 위한 CNN 모델 정의
숫자 0-9를 인식하는 모델입니다.

1단계: 기본 모델 구축 (solution1 수준)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DigitRecognizer(nn.Module):
    """숫자 인식을 위한 CNN 모델"""
    
    def __init__(self, num_classes=10):
        super(DigitRecognizer, self).__init__()
        
        # ==========================================
        # 1단계: 기본 모델 구축 (solution1 수준)
        # ==========================================
        # TODO 1: 첫 번째 컨볼루션 블록 구현 (기본 버전)
        # - 1개 입력 채널을 16개 출력 채널로 변환하는 Conv2d 레이어
        # - MaxPool2d 레이어 (2x2, stride=2)
        # 힌트: solution1/model.py의 conv1, pool1 참고
        # self.conv1 = nn.Conv2d(...)
        # self.pool1 = nn.MaxPool2d(...)
        
        # TODO 2: 두 번째 컨볼루션 블록 구현 (기본 버전)
        # - 16개 입력 채널을 32개 출력 채널로 변환하는 Conv2d 레이어
        # - MaxPool2d 레이어 (2x2, stride=2)
        # 힌트: solution1/model.py의 conv2, pool2 참고
        # self.conv2 = nn.Conv2d(...)
        # self.pool2 = nn.MaxPool2d(...)
        
        # TODO 3: 완전 연결 레이어 구현 (기본 버전)
        # - 첫 번째 Linear 레이어 (32 * 7 * 7 -> 64)
        # - 두 번째 Linear 레이어 (64 -> num_classes)
        # 힌트: solution1/model.py의 fc1, fc2 참고
        # self.fc1 = nn.Linear(...)
        # self.fc2 = nn.Linear(...)
        
        pass  # TODO: 위의 레이어들을 self에 할당하세요
    
    def forward(self, x):
        """
        TODO 4: forward 메서드를 구현하세요
        
        1단계 (기본 버전):
        - conv1 -> ReLU -> pool1
        - conv2 -> ReLU -> pool2
        - Flatten
        - fc1 -> ReLU -> fc2
        """
        # TODO: 1단계 기본 모델 구현
        
        return x  # TODO: 최종 출력 반환


def load_model(model_path='model.pth', device='cpu'):
    """
    TODO 5: 저장된 모델을 로드하는 함수를 구현하세요
    - DigitRecognizer 인스턴스 생성
    - torch.load를 사용하여 모델 가중치 로드
    - model.eval() 호출하여 평가 모드로 설정
    - 모델 반환
    힌트: solution1/model.py의 load_model 함수 참고
    """
    # TODO: 모델 인스턴스 생성
    
    # TODO: 모델 가중치 로드
    
    # TODO: 평가 모드 설정
    
    # TODO: 모델 반환
    pass


def predict(model, image_tensor, device='cpu'):
    """
    TODO 6: 이미지 텐서로부터 예측을 수행하는 함수를 구현하세요
    - model.eval() 호출
    - torch.no_grad() 컨텍스트 사용
    - 이미지를 디바이스로 이동
    - 모델에 입력하여 출력 얻기
    - softmax를 사용하여 확률 계산
    - argmax를 사용하여 예측된 클래스 얻기
    - 확신도(confidence) 계산
    - 예측된 클래스와 확신도 반환
    힌트: solution1/model.py의 predict 함수 참고
    """
    # TODO: 평가 모드 설정
    
    # TODO: no_grad 컨텍스트에서 예측 수행
    
    # TODO: 예측 결과 반환 (predicted.item(), confidence)
    pass
