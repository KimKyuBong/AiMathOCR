// 캔버스 요소 가져오기
const canvas = document.getElementById('drawingCanvas');
const ctx = canvas.getContext('2d');
const predictBtn = document.getElementById('predictBtn');
const clearBtn = document.getElementById('clearBtn');
const resultContent = document.getElementById('resultContent');
const resultContainer = document.getElementById('result');

// 그리기 상태
let isDrawing = false;
let lastX = 0;
let lastY = 0;

// 캔버스 초기화
ctx.fillStyle = 'white';
ctx.fillRect(0, 0, canvas.width, canvas.height);
ctx.strokeStyle = 'black';
ctx.lineWidth = 20;
ctx.lineCap = 'round';
ctx.lineJoin = 'round';

// 마우스 이벤트
canvas.addEventListener('mousedown', startDrawing);
canvas.addEventListener('mousemove', draw);
canvas.addEventListener('mouseup', stopDrawing);
canvas.addEventListener('mouseout', stopDrawing);

// 터치 이벤트 (모바일 지원)
canvas.addEventListener('touchstart', handleTouch);
canvas.addEventListener('touchmove', handleTouch);
canvas.addEventListener('touchend', stopDrawing);

function startDrawing(e) {
    isDrawing = true;
    const rect = canvas.getBoundingClientRect();
    lastX = e.clientX - rect.left;
    lastY = e.clientY - rect.top;
}

function draw(e) {
    if (!isDrawing) return;
    
    const rect = canvas.getBoundingClientRect();
    const currentX = e.clientX - rect.left;
    const currentY = e.clientY - rect.top;
    
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(currentX, currentY);
    ctx.stroke();
    
    lastX = currentX;
    lastY = currentY;
}

function stopDrawing() {
    if (isDrawing) {
        isDrawing = false;
    }
}

function handleTouch(e) {
    e.preventDefault();
    const touch = e.touches[0];
    const mouseEvent = new MouseEvent(e.type === 'touchstart' ? 'mousedown' : 
                                      e.type === 'touchmove' ? 'mousemove' : 'mouseup', {
        clientX: touch.clientX,
        clientY: touch.clientY
    });
    canvas.dispatchEvent(mouseEvent);
}

// 지우기 버튼
clearBtn.addEventListener('click', () => {
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    resultContainer.classList.add('hidden');
});

// 인식하기 버튼
predictBtn.addEventListener('click', async () => {
    // 캔버스 이미지를 Base64로 변환
    const imageData = canvas.toDataURL('image/png');
    
    // 로딩 표시
    resultContainer.classList.remove('hidden');
    resultContent.innerHTML = '<div class="loading">인식 중...</div>';
    predictBtn.disabled = true;
    
    try {
        // FormData 생성
        const formData = new FormData();
        formData.append('image', imageData);
        
        // API 호출
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.error) {
            resultContent.innerHTML = `<div class="error">오류: ${data.error}</div>`;
        } else {
            const confidencePercent = (data.confidence * 100).toFixed(2);
            resultContent.innerHTML = `
                <div class="prediction">${data.prediction}</div>
                <div class="confidence">신뢰도: ${confidencePercent}%</div>
            `;
        }
    } catch (error) {
        resultContent.innerHTML = `<div class="error">오류 발생: ${error.message}</div>`;
    } finally {
        predictBtn.disabled = false;
    }
});


