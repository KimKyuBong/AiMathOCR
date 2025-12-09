"""
문자 인식을 위한 간단한 CNN 모델 정의
숫자 0-9를 인식하는 모델입니다.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DigitRecognizer(nn.Module):
    """숫자 인식을 위한 CNN 모델"""
    
    def __init__(self, num_classes=10):
        super(DigitRecognizer, self).__init__()
        # 첫 번째 컨볼루션 블록
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout2d(0.25)
        
        # 두 번째 컨볼루션 블록
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout2d(0.25)
        
        # 완전 연결 레이어
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.dropout3 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)
    
    def forward(self, x):
        # 첫 번째 컨볼루션 블록
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = self.dropout1(x)
        
        # 두 번째 컨볼루션 블록
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.dropout2(x)
        
        # Flatten
        x = x.view(-1, 64 * 7 * 7)
        
        # 완전 연결 레이어
        x = F.relu(self.fc1(x))
        x = self.dropout3(x)
        x = self.fc2(x)
        
        return x


def load_model(model_path='model.pth', device='cpu'):
    """저장된 모델을 로드합니다."""
    model = DigitRecognizer()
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

