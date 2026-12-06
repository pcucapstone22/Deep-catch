import io
import os
import sys
import sqlite3
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image
from torchvision import models, transforms

# ==============================================================================
# [0] 추론 정합성 및 앙상블 보정 설정 스위치 [각주 1]
# ==============================================================================
# dataset.py 기준: {'real': 0, 'fake': 1} -> Softmax 출력 텐서에서 가짜(Fake) 확률을 추출할 인덱스
FAKE_CLASS_INDEX = 1

# 가중치(.pth) 로드 시 모델 레이어 변수명과 체크포인트 키의 1:1 일치를 엄격히 검증
STRICT_WEIGHT_LOADING = True

# 앙상블 가중치 및 고신뢰 보정(High-Confidence Boost) 하이퍼파라미터 [각주 2]
ENSEMBLE_WEIGHTS = {
    "spatial": 0.35,      # RGB 공간 영역 모델(EfficientNet-B0) 기본 비중
    "frequency": 0.20,    # 2D DCT 주파수 모델(4-Layer CNN) 기본 비중 (JPEG 압축 오탐 억제를 위해 0.3 -> 0.2 하향)
    "dual_stream": 0.45,  # 공간+주파수 1792차원 융합 모델 기본 비중
}
HIGH_CONFIDENCE_THRESHOLD = 0.90  # 단일 모델이 "매우 확실한 가짜"로 판단하는 기준 확률 (90%)
MIN_SUPPORT_PROB = 0.10           # 다른 모델 중 최소 1개 이상이 뒷받침해야 하는 최소 확률 (10%)
DECISION_THRESHOLD = 45.0         # 최종 FAKE / REAL 판별 임계값 (%)


# ==============================================================================
# [1] 경로 및 SQLite 데이터베이스 모듈 [각주 3]
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))      # 현재 실행 중인 main.py의 절대 경로 (backend/)
PARENT_DIR = os.path.dirname(BASE_DIR)                     # 프로젝트 상위 루트 경로 (Deep-catch/)
if PARENT_DIR not in sys.path:
    # backend/ 디렉터리 내부에서 실행하더라도 루트 경로의 dataset.py를 정상 임포트할 수 있도록 탐색 경로 추가
    sys.path.insert(0, PARENT_DIR)

DB_PATH = os.path.join(BASE_DIR, "deepfake_detector.db")   # 탐지 이력 저장용 SQLite 파일 경로
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")         # 학습된 .pth 가중치 파일 기본 디렉토리 (backend/saved_models/)
ROOT_MODEL_DIR = os.path.join(PARENT_DIR, "saved_models")  # 루트 기준 학습 시 생성되는 가중치 디렉토리 (saved_models/)


def _resolve_frontend_dir() -> str:
    """
    index.html, style.css, app.js가 위치한 프론트엔드 폴더를 자동 탐색합니다. [각주 4]
    - 단일 폴더 배포 환경과 backend/·frontend/ 분리 구조를 모두 지원합니다.
    """
    frontend_sibling = os.path.join(PARENT_DIR, "frontend")
    for candidate in (BASE_DIR, frontend_sibling, PARENT_DIR):
        if os.path.exists(os.path.join(candidate, "index.html")):
            return candidate
    return BASE_DIR


FRONTEND_DIR = _resolve_frontend_dir()


def init_db(db_path: str = DB_PATH) -> None:
    """
    탐지 이력을 저장할 SQLite 테이블(detection_logs)을 초기화합니다. [각주 5]
    - IF NOT EXISTS 구문으로 기존 데이터가 있을 경우 덮어쓰지 않고 안전하게 건너뜁니다.
    """
    abs_path = os.path.abspath(db_path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)

    conn = sqlite3.connect(abs_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS detection_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                prediction TEXT NOT NULL,
                fake_probability REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()
    finally:
        # 예외 발생 여부와 무관하게 SQLite 파일 잠금(Lock)을 안전하게 해제
        conn.close()


def save_result_to_db(
    filename: str,
    prediction: str,
    fake_probability: float,
    db_path: str = DB_PATH,
) -> None:
    """
    판별 결과를 detection_logs 테이블에 안전하게 기록합니다. [각주 5]
    - '?' 플레이스홀더(파라미터 바인딩)를 사용해 파일명의 특수문자나 SQL 인젝션 공격을 원천 차단합니다.
    """
    abs_path = os.path.abspath(db_path)
    init_db(abs_path)

    conn = sqlite3.connect(abs_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO detection_logs (filename, prediction, fake_probability)
            VALUES (?, ?, ?)
            """,
            (filename, prediction, float(fake_probability)),
        )
        conn.commit()
    finally:
        conn.close()


# ==============================================================================
# [2] 학습 원본 전처리(dataset.py) 및 모델(composite_detector_models.py) 연동 [각주 6]
# ==============================================================================
try:
    # 학습 파이프라인(train_all.py)과 동일한 전처리 함수를 직접 임포트해 학습-추론 불일치 방지
    from dataset import generate_dct_frequency_map
    PREPROCESS_SOURCE = "dataset.py (학습 원본 DCT 전처리 연동)"
except ImportError:
    # 단독 배포 환경에서 dataset.py가 누락된 경우에도 동일 수식으로 동작하도록 폴백 함수 정의
    PREPROCESS_SOURCE = "main.py (dataset.py 동일 수식 폴백)"

    def generate_dct_frequency_map(
        img_np: np.ndarray, target_size: tuple[int, int] = (256, 256)
    ) -> torch.Tensor:
        """
        dataset.py와 동일한 2D DCT 변환 및 0~1 Min-Max 정규화 폴백 함수: [각주 7]
        cv2.resize(256x256) -> RGB2GRAY -> cv2.dct -> np.log1p -> Min-Max(0~1)
        """
        # 1. 입력 해상도를 256x256으로 고정해 주파수 격자 기준 통일
        img_resized = cv2.resize(img_np, target_size)
        # 2. 색상 정보 대신 휘도(밝기) 성분의 고주파 패턴만 추출하기 위해 흑백 변환
        gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)
        gray_float = np.float32(gray)
        # 3. 2차원 이산 코사인 변환(2D DCT) 수행: 좌상단(저주파) -> 우하단(고주파) 에너지 분포 추출
        dct_coefficients = cv2.dct(gray_float)
        # 4. 저주파(DC 성분)와 고주파 간의 극심한 값 편차를 압축하기 위해 log(1 + |x|) 스케일링
        dct_log = np.log1p(np.abs(dct_coefficients))

        # 5. 이미지별 밝기·대비 차이를 제거하기 위해 최솟값·최댓값 기준 [0.0, 1.0] 정규화
        min_val, max_val = np.min(dct_log), np.max(dct_log)
        if max_val - min_val > 1e-6:
            dct_norm = (dct_log - min_val) / (max_val - min_val)
        else:
            dct_norm = np.zeros_like(dct_log)

        # 6. PyTorch Conv2d 입력 규격([Channels=1, Height=256, Width=256])으로 차원 확장
        return torch.tensor(dct_norm, dtype=torch.float32).unsqueeze(0)


try:
    # 학습 시 사용한 3종 신경망 아키텍처 원본 클래스를 직접 임포트
    from composite_detector_models import (
        SpatialCNNDetector,
        FrequencyNoiseDetector,
        DualStreamDeepfakeDetector,
    )
    MODEL_SOURCE = "composite_detector_models.py (학습 원본 아키텍처 연동)"
except ImportError:
    # 모듈 누락 시에도 가중치(.pth) 키 구조가 100% 호환되도록 동일 아키텍처 폴백 정의
    MODEL_SOURCE = "main.py (내장 폴백 아키텍처)"

    class SpatialCNNDetector(nn.Module):
        """[모델 1] EfficientNet-B0 기반 공간(RGB) 픽셀 질감 및 경계 왜곡 탐지기"""
        def __init__(self, num_classes: int = 2):
            super().__init__()
            self.backbone = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.DEFAULT
            )
            self.out_features = self.backbone.classifier[1].in_features  # 1280차원
            self.backbone.classifier = nn.Identity()
            self.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(self.out_features, num_classes),
            )

        def forward(self, rgb_image: torch.Tensor) -> torch.Tensor:
            return self.classifier(self.backbone(rgb_image))

    class FrequencyNoiseDetector(nn.Module):
        """[모델 2] 4층 경량 CNN 기반 2D DCT 고주파 격자 노이즈 탐지기"""
        def __init__(self, in_channels: int = 1, num_classes: int = 2):
            super().__init__()
            self.lightweight_cnn = nn.Sequential(
                nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(512),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
            )
            self.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(512, num_classes),
            )

        def forward(self, freq_image: torch.Tensor) -> torch.Tensor:
            return self.classifier(self.lightweight_cnn(freq_image))

    class DualStreamDeepfakeDetector(nn.Module):
        """[모델 3] EfficientNet-B0(1280D) + ResNet-18(512D) 특징 결합(1792D) 하이브리드 탐지기"""
        def __init__(self, num_classes: int = 2):
            super().__init__()
            self.spatial_stream = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.DEFAULT
            )
            in_features_eff = self.spatial_stream.classifier[1].in_features
            self.spatial_stream.classifier = nn.Identity()

            self.freq_stream = models.resnet18(
                weights=models.ResNet18_Weights.DEFAULT
            )
            # 1채널 DCT 입력을 받기 위해 첫 합성곱 레이어 입력 채널을 3 -> 1로 수정
            self.freq_stream.conv1 = nn.Conv2d(
                1, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
            in_features_res = self.freq_stream.fc.in_features
            self.freq_stream.fc = nn.Identity()

            fusion_dim = in_features_eff + in_features_res  # 1280 + 512 = 1792차원
            self.classifier = nn.Sequential(
                nn.Linear(fusion_dim, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(512, num_classes),
            )

        def forward(
            self, rgb_image: torch.Tensor, dct_image: torch.Tensor
        ) -> torch.Tensor:
            spatial_features = self.spatial_stream(rgb_image)
            freq_features = self.freq_stream(dct_image)
            fused_features = torch.cat((spatial_features, freq_features), dim=1)
            return self.classifier(fused_features)


# ==============================================================================
# [3] FastAPI 서버 및 모델 가중치 초기화 [각주 8]
# ==============================================================================
app = FastAPI(
    title="Deep-catch Backend API",
    description="공간(RGB) 및 2D DCT 주파수 3종 모델 앙상블 딥페이크 탐지 API",
    version="1.3.0",
)

# 외부 도메인(GitHub Codespaces 공개 포트, ngrok 등) 프론트엔드 연동을 위한 CORS 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db(DB_PATH)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

spatial_model = SpatialCNNDetector(num_classes=2).to(device)
freq_model = FrequencyNoiseDetector(in_channels=1, num_classes=2).to(device)
dual_model = DualStreamDeepfakeDetector(num_classes=2).to(device)


def load_weights_safely(model: nn.Module, filenames: list[str]) -> bool:
    """
    backend/saved_models, 루트 saved_models, 현재 폴더, 상위 폴더 순으로 .pth 가중치를 탐색해 로드합니다. [각주 8]
    - 손상된 빈 파일(<1KB) 필터링 및 다중 GPU 학습 체크포인트('module.' 접두사) 자동 정제를 수행합니다.
    """
    search_dirs = [MODEL_DIR, ROOT_MODEL_DIR, BASE_DIR, PARENT_DIR]
    for filename in filenames:
        for folder in search_dirs:
            path = os.path.join(folder, filename)
            if os.path.exists(path):
                if os.path.getsize(path) < 1024:
                    print(f"[오류] 가중치 파일({path}) 손상 의심 (크기: {os.path.getsize(path)}B)")
                    return False

                try:
                    ckpt = torch.load(path, map_location=device)
                    state_dict = (
                        ckpt["model_state_dict"]
                        if isinstance(ckpt, dict) and "model_state_dict" in ckpt
                        else ckpt
                    )
                    # DataParallel 환경에서 저장된 'module.' 접두사 제거
                    cleaned_state_dict = {
                        k.replace("module.", ""): v for k, v in state_dict.items()
                    }
                    model.load_state_dict(
                        cleaned_state_dict, strict=STRICT_WEIGHT_LOADING
                    )
                    print(f"[백엔드] 가중치 정밀 로드 완료: {path}")
                    return True
                except Exception as exc:
                    print(f"[오류] 가중치({path}) 로드 실패: {exc}")
                    return False

    print(f"[안내] {filenames[0]} 파일이 없어 초기 가중치 상태로 실행됩니다.")
    return False


WEIGHTS_STATUS = {
    "spatial": load_weights_safely(spatial_model, ["best_Spatial.pth", "spatial_model.pth"]),
    "frequency": load_weights_safely(freq_model, ["best_Frequency.pth", "frequency_model.pth"]),
    "dual_stream": load_weights_safely(dual_model, ["best_DualStream.pth", "dual_stream_model.pth"]),
}
print(
    f"[시스템] 모델: {MODEL_SOURCE} | 전처리: {PREPROCESS_SOURCE} | 가중치: {WEIGHTS_STATUS}"
)

# 추론 시 Dropout 비활성화 및 BatchNorm 러닝 통계량 고정을 위해 평가 모드(.eval()) 전환 [각주 9]
spatial_model.eval()
freq_model.eval()
dual_model.eval()

# 학습 시(train_all.py)와 동일한 ImageNet 평균·표준편차 정규화 파이프라인
rgb_transform = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def preprocess_image(image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    """PIL 이미지를 배치 차원([1, C, H, W])이 포함된 공간(RGB) 텐서와 2D DCT 주파수 텐서로 변환합니다."""
    rgb_tensor = rgb_transform(image).unsqueeze(0).to(device)

    img_np = np.array(image)
    dct_single = generate_dct_frequency_map(img_np, target_size=(256, 256))
    dct_tensor = dct_single.unsqueeze(0).to(device)

    return rgb_tensor, dct_tensor


def compute_calibrated_ensemble(
    p_spatial: float, p_freq: float, p_dual: float
) -> tuple[float, str]:
    """
    3종 모델 확률을 결합하여 최종 가짜 확률(%)과 보정 적용 사유를 반환합니다. [각주 10]
    - 1단계: 가중 소프트 보팅(0.35 : 0.20 : 0.45)으로 기본 앙상블 점수 산출
    - 2단계: 단일 모델 고신뢰 탐지(>=90%) 시 보조 모델 뒷받침(>=10%) 여부를 검증해 선택적 상향 보정 수행
    """
    # [1단계] 기본 가중 평균 산출
    base_score = (
        p_spatial * ENSEMBLE_WEIGHTS["spatial"]
        + p_freq * ENSEMBLE_WEIGHTS["frequency"]
        + p_dual * ENSEMBLE_WEIGHTS["dual_stream"]
    )

    probs = [p_spatial, p_freq, p_dual]
    max_prob = max(probs)
    sorted_probs = sorted(probs, reverse=True)
    second_prob = sorted_probs[1]  # 두 번째로 높은 보조 모델의 의심 확률

    # [2단계] 단일 고신뢰 보정 (High-Confidence Boost)
    # 조건 A: 최고 확률 모델이 90%(HIGH_CONFIDENCE_THRESHOLD) 이상으로 강한 이상 징후를 감지
    # 조건 B: 두 번째 모델도 최소 10%(MIN_SUPPORT_PROB) 이상의 의심 신호를 보임 (단독 JPEG 오탐 필터링)
    if max_prob >= HIGH_CONFIDENCE_THRESHOLD and second_prob >= MIN_SUPPORT_PROB:
        # 최고 탐지 점수(65%)와 기본 가중 평균(35%)을 블렌딩하여 평균 희석 현상 방지
        calibrated_score = (max_prob * 0.65) + (base_score * 0.35)
        strategy = "high_confidence_boost"
    else:
        calibrated_score = base_score
        strategy = "weighted_soft_voting"

    return round(calibrated_score * 100.0, 2), strategy


# ==============================================================================
# [4] REST API 엔드포인트 및 프론트엔드 정적 파일 서빙 [각주 11]
# ==============================================================================
@app.get("/api/health")
def health_check():
    """서버 가동 상태, 아키텍처 출처, 가중치 로드 및 앙상블 보정 설정을 반환합니다."""
    return {
        "status": "online",
        "service": "Deep-catch Backend API",
        "device": str(device),
        "model_source": MODEL_SOURCE,
        "preprocess_source": PREPROCESS_SOURCE,
        "weights_loaded": WEIGHTS_STATUS,
        "ensemble_weights": ENSEMBLE_WEIGHTS,
        "decision_threshold": DECISION_THRESHOLD,
    }


@app.post("/api/predict")
async def predict_deepfake(file: UploadFile = File(...)):
    """업로드된 이미지를 3종 AI 모델로 앙상블 추론하고 보정된 판별 결과를 반환합니다."""
    # 1. MIME 타입 검증으로 이미지 외 악성 스크립트·실행 파일 업로드 차단
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400, detail="이미지 파일(JPG, PNG, WEBP)만 업로드할 수 있습니다."
        )

    # 2. 디스크 임시 파일 저장 없이 메모리 스트림(BytesIO)에서 즉시 디코딩 및 RGB 3채널 통일
    try:
        raw_bytes = await file.read()
        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(
            status_code=400, detail="이미지 파일을 읽을 수 없습니다. 파일 손상 여부를 확인하세요."
        )

    rgb_tensor, dct_tensor = preprocess_image(image)

    # 3. 역전파 그래프 생성을 비활성화(torch.no_grad)해 VRAM 절약 및 추론 속도 최적화
    with torch.no_grad():
        p_spatial = F.softmax(spatial_model(rgb_tensor), dim=1)[0][FAKE_CLASS_INDEX].item()
        p_freq = F.softmax(freq_model(dct_tensor), dim=1)[0][FAKE_CLASS_INDEX].item()
        p_dual = F.softmax(dual_model(rgb_tensor, dct_tensor), dim=1)[0][FAKE_CLASS_INDEX].item()

    spatial_pct = round(p_spatial * 100.0, 2)
    freq_pct = round(p_freq * 100.0, 2)
    dual_pct = round(p_dual * 100.0, 2)

    # 4. 보정된 앙상블 확률 산출 및 임계값(45.0%) 기반 최종 판정
    ensemble_prob, voting_strategy = compute_calibrated_ensemble(
        p_spatial, p_freq, p_dual
    )
    is_fake = bool(ensemble_prob >= DECISION_THRESHOLD)
    prediction = "FAKE (가짜)" if is_fake else "REAL (진짜)"
    safe_filename = file.filename or "uploaded_image.png"

    # 5. 판별 이력을 SQLite3 데이터베이스에 영구 저장
    save_result_to_db(safe_filename, prediction, ensemble_prob, db_path=DB_PATH)

    return {
        "filename": safe_filename,
        "prediction": prediction,
        "is_fake": is_fake,
        "fake_probability": ensemble_prob,
        "voting_strategy": voting_strategy,
        "spatial_probability": spatial_pct,
        "frequency_probability": freq_pct,
        "dual_probability": dual_pct,
        "details": {
            "spatial": spatial_pct,
            "frequency": freq_pct,
            "dual_stream": dual_pct,
        },
    }


@app.get("/api/logs")
def get_detection_logs(limit: int = 10):
    """SQLite에서 최근 탐지 이력을 최신순(id DESC)으로 조회해 전달합니다."""
    init_db(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # 컬럼명을 키로 갖는 딕셔너리 형태 반환을 위해 Row 팩토리 지정
    try:
        cursor = conn.cursor()
        rows = cursor.execute(
            """
            SELECT id, filename, prediction, fake_probability, created_at
            FROM detection_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


@app.get("/", response_class=HTMLResponse)
def serve_index():
    """루트 경로(/) 접속 시 프론트엔드 메인 화면(index.html)을 서빙합니다."""
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path, media_type="text/html; charset=utf-8")
    return HTMLResponse(
        "<h3>Deep-catch Backend Running</h3><p>index.html 파일을 찾을 수 없습니다.</p>"
    )


@app.get("/style.css")
def serve_css():
    css_path = os.path.join(FRONTEND_DIR, "style.css")
    if os.path.exists(css_path):
        return FileResponse(css_path, media_type="text/css; charset=utf-8")
    raise HTTPException(status_code=404, detail="style.css not found")


@app.get("/app.js")
def serve_js():
    js_path = os.path.join(FRONTEND_DIR, "app.js")
    if os.path.exists(js_path):
        return FileResponse(js_path, media_type="application/javascript; charset=utf-8")
    raise HTTPException(status_code=404, detail="app.js not found")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
