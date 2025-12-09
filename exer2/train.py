"""
MNIST 데이터셋을 사용하여 숫자 인식 모델을 학습합니다.

2단계: 발전된 모델로 개선 (solution2 수준) - epochs=10 권장

참고: 1단계 기본 모델은 이미 완성되었다고 가정합니다.
이제 발전된 모델을 학습합니다.

TODO: 아래 함수들을 구현하세요.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import DigitRecognizer
import os


def train_model(epochs=10, batch_size=64, learning_rate=0.001, device='cpu'):
    """
    모델을 학습합니다.
    
    2단계: 발전된 모델 (epochs=10 권장)
    """
    
    # TODO 1: 디바이스 설정
    # - CUDA > MPS > CPU 순서로 우선순위 설정
    # - device가 'cpu'인 경우:
    #   if torch.cuda.is_available():
    #       device = torch.device('cuda')
    #   elif torch.backends.mps.is_available():
    #       device = torch.device('mps')
    #   else:
    #       device = torch.device('cpu')
    # - device가 'cpu'가 아닌 경우: device = torch.device(device)
    # 힌트: solution2/train.py 참고
    
    print(f"사용 중인 디바이스: {device}")
    
    # TODO 2: 데이터 변환 정의
    # - transforms.Compose를 사용하여 변환 파이프라인 생성
    # - transforms.ToTensor() 추가
    # - transforms.Normalize((0.1307,), (0.3081,)) 추가 (MNIST 평균, 표준편차)
    # transform = transforms.Compose([...])
    # 힌트: solution2/train.py 참고
    
    # TODO 3: 학습 데이터셋 로드
    # - datasets.MNIST 사용
    # - root='./data', train=True, download=True, transform=transform
    # train_dataset = datasets.MNIST(...)
    # 힌트: solution2/train.py 참고
    
    # TODO 4: 테스트 데이터셋 로드
    # - datasets.MNIST 사용
    # - root='./data', train=False, download=True, transform=transform
    # test_dataset = datasets.MNIST(...)
    # 힌트: solution2/train.py 참고
    
    # TODO 5: DataLoader 생성
    # - train_loader: batch_size=batch_size, shuffle=True
    # - test_loader: batch_size=batch_size, shuffle=False
    # train_loader = DataLoader(...)
    # test_loader = DataLoader(...)
    # 힌트: solution2/train.py 참고
    
    # TODO 6: 모델 초기화
    # - DigitRecognizer 인스턴스 생성 (num_classes=10)
    # - 모델을 디바이스로 이동 (.to(device))
    # model = DigitRecognizer(...).to(device)
    # 힌트: solution2/train.py 참고
    
    # TODO 7: 손실 함수 및 옵티마이저 정의
    # - criterion: CrossEntropyLoss
    # - optimizer: Adam (learning_rate=learning_rate)
    # criterion = nn.CrossEntropyLoss()
    # optimizer = optim.Adam(...)
    # 힌트: solution2/train.py 참고
    
    # 학습 루프
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            # TODO 8: 데이터를 디바이스로 이동
            # images, labels = images.to(device), labels.to(device)
            # 힌트: solution2/train.py 참고
            
            # TODO 9: Forward pass
            # - optimizer.zero_grad() 호출
            # - 모델에 images 입력하여 outputs 얻기
            # - criterion을 사용하여 loss 계산
            # optimizer.zero_grad()
            # outputs = model(...)
            # loss = criterion(...)
            # 힌트: solution2/train.py 참고
            
            # TODO 10: Backward pass
            # - loss.backward() 호출
            # - optimizer.step() 호출
            # loss.backward()
            # optimizer.step()
            # 힌트: solution2/train.py 참고
            
            # 통계 계산
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            if batch_idx % 100 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Batch [{batch_idx}/{len(train_loader)}], '
                      f'Loss: {loss.item():.4f}, Accuracy: {100*correct/total:.2f}%')
        
        # 에포크별 평균 손실 및 정확도
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        print(f'Epoch [{epoch+1}/{epochs}] 완료 - Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%')
        
        # TODO 11: 테스트 정확도 계산
        # - model.eval() 호출
        # - torch.no_grad() 컨텍스트 사용
        # - test_loader를 순회하며 예측 수행
        # - 정확도 계산 및 출력
        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            # TODO: test_loader를 순회하며 예측 수행
            # for images, labels in test_loader:
            #     images, labels = images.to(device), labels.to(device)
            #     outputs = model(images)
            #     _, predicted = torch.max(outputs.data, 1)
            #     test_total += labels.size(0)
            #     test_correct += (predicted == labels).sum().item()
            # 힌트: solution2/train.py 참고
        
        test_acc = 100 * test_correct / test_total
        print(f'테스트 정확도: {test_acc:.2f}%\n')
    
    # TODO 12: 모델 저장
    # - 'models' 디렉토리 생성 (os.makedirs 사용, exist_ok=True)
    # - torch.save를 사용하여 모델 저장
    # - 모델 경로: 'models/model.pth'
    # os.makedirs('models', exist_ok=True)
    # model_path = 'models/model.pth'
    # torch.save(model.state_dict(), model_path)
    # print(f'모델이 {model_path}에 저장되었습니다.')
    # 힌트: solution2/train.py 참고
    
    return model


if __name__ == '__main__':
    # 2단계: 발전된 모델 학습 (epochs=10)
    train_model(epochs=10, batch_size=64, learning_rate=0.001)
