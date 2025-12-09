"""
문자 인식을 위한 CNN 모델 정의
숫자 0-9를 인식하는 모델입니다.

2단계: 발전된 모델로 개선 (solution2 수준)

참고: 1단계 기본 모델은 이미 완성되었다고 가정합니다.
이제 기본 모델을 개선하여 성능을 향상시킵니다.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DigitRecognizer(nn.Module):
    """숫자 인식을 위한 CNN 모델"""
    
    def __init__(self, num_classes=10):
        super(DigitRecognizer, self).__init__()
        
        # ==========================================
        # 1단계: 기본 모델 (이미 완성됨)
        # ==========================================
        # 기본 모델 구조 (1단계에서 완성)
        # self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        # self.pool1 = nn.MaxPool2d(2, 2)
        # self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        # self.pool2 = nn.MaxPool2d(2, 2)
        # self.fc1 = nn.Linear(32 * 7 * 7, 64)
        # self.fc2 = nn.Linear(64, num_classes)
        
        # ==========================================
        # 2단계: 발전된 모델로 개선 (solution2 수준)
        # ==========================================
        # TODO 1: 필터 개수 증가 및 더 깊은 구조
        # - 첫 번째 블록: conv1(32) + conv2(32) - 필터 개수 16→32로 증가, 2개 레이어로 확장
        # - 두 번째 블록: conv3(64) + conv4(64) - 필터 개수 32→64로 증가, 2개 레이어로 확장
        # 힌트: solution2/model.py의 conv1, conv2, conv3, conv4 참고
        # self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        # self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        # self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        
        # TODO 2: BatchNorm 추가
        # - 각 컨볼루션 레이어 후에 BatchNorm2d 추가
        # - 학습 안정화를 위해
        # 힌트: solution2/model.py의 bn1, bn2, bn3, bn4 참고
        # self.bn1 = nn.BatchNorm2d(32)
        # self.bn2 = nn.BatchNorm2d(32)
        # self.bn3 = nn.BatchNorm2d(64)
        # self.bn4 = nn.BatchNorm2d(64)
        
        # TODO 3: 풀링 레이어 유지
        # - MaxPool2d 레이어는 그대로 유지
        # self.pool1 = nn.MaxPool2d(2, 2)
        # self.pool2 = nn.MaxPool2d(2, 2)
        
        # TODO 4: Dropout 추가
        # - 각 풀링 레이어 후에 Dropout2d 추가
        # - 완전 연결 레이어 사이에 Dropout 추가
        # - 과적합 방지를 위해
        # 힌트: solution2/model.py의 dropout1, dropout2, dropout3 참고
        # self.dropout1 = nn.Dropout2d(0.25)
        # self.dropout2 = nn.Dropout2d(0.25)
        # self.dropout3 = nn.Dropout(0.5)
        
        # TODO 5: FC 레이어 크기 증가
        # - fc1: 64 -> 128로 증가 (더 많은 특징 조합)
        # 힌트: solution2/model.py의 fc1 참고
        # self.fc1 = nn.Linear(64 * 7 * 7, 128)
        # self.fc2 = nn.Linear(128, num_classes)
        
        pass  # TODO: 위의 레이어들을 self에 할당하세요
    
    def forward(self, x):
        """
        TODO 6: forward 메서드를 구현하세요
        
        2단계 (개선 버전):
        - 첫 번째 블록: conv1 -> bn1 -> ReLU -> conv2 -> bn2 -> ReLU -> pool1 -> dropout1
        - 두 번째 블록: conv3 -> bn3 -> ReLU -> conv4 -> bn4 -> ReLU -> pool2 -> dropout2
        - Flatten
        - fc1 -> ReLU -> dropout3 -> fc2
        힌트: solution2/model.py의 forward 메서드 참고
        """
        # TODO: 2단계 개선된 모델 구현
        
        return x  # TODO: 최종 출력 반환


def load_model(model_path='model.pth', device='cpu'):
    """
    TODO 7: 저장된 모델을 로드하는 함수를 구현하세요
    - DigitRecognizer 인스턴스 생성
    - torch.load를 사용하여 모델 가중치 로드
    - model.eval() 호출하여 평가 모드로 설정
    - 모델 반환
    힌트: solution2/model.py의 load_model 함수 참고
    """
    # TODO: 모델 인스턴스 생성
    
    # TODO: 모델 가중치 로드
    
    # TODO: 평가 모드 설정
    
    # TODO: 모델 반환
    pass


def predict(model, image_tensor, device='cpu'):
    """
    TODO 8: 이미지 텐서로부터 예측을 수행하는 함수를 구현하세요
    - model.eval() 호출
    - torch.no_grad() 컨텍스트 사용
    - 이미지를 디바이스로 이동
    - 모델에 입력하여 출력 얻기
    - softmax를 사용하여 확률 계산
    - argmax를 사용하여 예측된 클래스 얻기
    - 확신도(confidence) 계산
    - 예측된 클래스와 확신도 반환
    힌트: solution2/model.py의 predict 함수 참고
    """
    # TODO: 평가 모드 설정
    
    # TODO: no_grad 컨텍스트에서 예측 수행
    
    # TODO: 예측 결과 반환 (predicted.item(), confidence)
    pass
