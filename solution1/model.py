"""
문자 인식을 위한 단순화된 CNN 모델 정의
숫자 0-9를 인식하는 간단한 모델입니다.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleDigitRecognizer(nn.Module):
    """숫자 인식을 위한 단순화된 CNN 모델"""
    
    def __init__(self, num_classes=10):
        super(SimpleDigitRecognizer, self).__init__()
        # 첫 번째 컨볼루션 블록 (단순화: conv 1개만)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        # 두 번째 컨볼루션 블록 (단순화: conv 1개만)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        # 완전 연결 레이어 (단순화: 크기 감소)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, num_classes)
    
    def forward(self, x):
        # 첫 번째 컨볼루션 블록
        x = F.relu(self.conv1(x))
        x = self.pool1(x)  # 28×28 → 14×14
        
        # 두 번째 컨볼루션 블록
        x = F.relu(self.conv2(x))
        x = self.pool2(x)  # 14×14 → 7×7
        
        # Flatten
        x = x.view(-1, 32 * 7 * 7)
        
        # 완전 연결 레이어
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        
        return x


def load_model(model_path='model.pth', device='cpu'):
    """저장된 모델을 로드합니다."""
    model = SimpleDigitRecognizer()
    # device가 문자열이면 torch.device로 변환
    if isinstance(device, str):
        device_obj = torch.device(device)
    else:
        device_obj = device
    model.load_state_dict(torch.load(model_path, map_location=device_obj))
    model.to(device_obj)
    model.eval()
    return model


def predict(model, image_tensor, device='cpu'):
    """이미지 텐서로부터 예측을 수행합니다."""
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        predicted = torch.argmax(probabilities, dim=1)
        confidence = probabilities[0][predicted].item()
    return predicted.item(), confidence


