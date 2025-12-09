"""
MNIST 데이터셋을 사용하여 단순화된 숫자 인식 모델을 학습합니다.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import SimpleDigitRecognizer
import os


def train_model(epochs=5, batch_size=64, learning_rate=0.001, device='cpu'):
    """모델을 학습합니다."""
    
    # 디바이스 설정 (CUDA > MPS > CPU 순서로 우선순위)
    if device == 'cpu':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(device)
    print(f"사용 중인 디바이스: {device}")
    
    # 데이터 변환
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # 데이터셋 로드
    train_dataset = datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )
    
    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # 모델 초기화
    model = SimpleDigitRecognizer(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 학습 루프
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # 통계
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            if batch_idx % 200 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Batch [{batch_idx}/{len(train_loader)}], '
                      f'Loss: {loss.item():.4f}, Accuracy: {100*correct/total:.2f}%')
        
        # 에포크별 평균 손실 및 정확도
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        print(f'Epoch [{epoch+1}/{epochs}] 완료 - Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%')
        
        # 테스트 정확도 계산
        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()
        
        test_acc = 100 * test_correct / test_total
        print(f'테스트 정확도: {test_acc:.2f}%\n')
    
    # 모델 저장
    os.makedirs('models', exist_ok=True)
    model_path = 'models/model.pth'
    torch.save(model.state_dict(), model_path)
    print(f'모델이 {model_path}에 저장되었습니다.')
    
    return model


if __name__ == '__main__':
    train_model(epochs=5, batch_size=64, learning_rate=0.001)


