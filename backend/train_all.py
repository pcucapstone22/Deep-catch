import os
import glob
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import DeepfakePreprocessingDataset
from composite_detector_models import (
    SpatialCNNDetector,
    FrequencyNoiseDetector,
    DualStreamDeepfakeDetector,
)


# ==============================================================================
# [1] Deepfake and Real Images 전용 데이터셋 로더 (대소문자 및 공식 분할 자동 지원) [각주 1]
# ==============================================================================
def _gather_class_files(base_dir, class_name):
    """
    지정된 경로에서 'Real'/'real' 또는 'Fake'/'fake' 폴더 내 이미지 파일을 대소문자 구분 없이 수집합니다.
    - Linux(GitHub Codespaces 등) 환경에서 폴더명 대문자(Real, Fake)로 인한 누락을 방지합니다.
    """
    valid_exts = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.JPG", "*.JPEG", "*.PNG")
    files = []

    # Real / real 또는 Fake / fake 후보 폴더 탐색
    candidates = [class_name.capitalize(), class_name.lower(), class_name.upper()]
    for folder_name in dict.fromkeys(candidates):
        target_dir = os.path.join(base_dir, folder_name)
        if os.path.isdir(target_dir):
            for ext in valid_exts:
                files.extend(glob.glob(os.path.join(target_dir, ext)))
    return sorted(list(set(files)))


def load_deepfake_and_real_dataset(data_root, max_train_per_class=15000, max_val_per_class=3000, seed=42):
    """
    Kaggle 'Deepfake and Real Images' 데이터셋 전용 샘플 수집 함수입니다. [각주 1, 각주 2]
    - 공식 Train / Validation 폴더가 존재하면 공식 분할을 그대로 사용하여 평가 신뢰도를 높입니다.
    - Train / Validation 폴더 없이 Real / Fake만 있는 구조라면 자동으로 8:2 비율로 분할합니다.

    :param data_root: 데이터셋 최상위 경로 (예: './extracted_data' 또는 './Dataset')
    :param max_train_per_class: 학습용 클래스당 최대 샘플 수 (RTX 3060 기준 15,000장 권장, 전체 사용 시 None)
    :param max_val_per_class: 검증용 클래스당 최대 샘플 수 (전체 사용 시 None)
    :param seed: 재현성을 위한 난수 시드
    :return: (train_samples, val_samples) 튜플
    """
    rng = random.Random(seed)

    # 1) 공식 Train / Validation(또는 Val) 하위 폴더가 존재하는지 탐색
    train_dir = None
    val_dir = None
    for name in ("Train", "train"):
        if os.path.isdir(os.path.join(data_root, name)):
            train_dir = os.path.join(data_root, name)
            break
    for name in ("Validation", "validation", "Val", "val"):
        if os.path.isdir(os.path.join(data_root, name)):
            val_dir = os.path.join(data_root, name)
            break

    # [케이스 A] 공식 Train / Validation 폴더가 분리된 경우
    if train_dir and val_dir:
        print(f"[데이터셋] 공식 분할 구조 감지 -> Train: '{train_dir}' | Val: '{val_dir}'")
        tr_real = _gather_class_files(train_dir, "real")
        tr_fake = _gather_class_files(train_dir, "fake")
        va_real = _gather_class_files(val_dir, "real")
        va_fake = _gather_class_files(val_dir, "fake")

        rng.shuffle(tr_real)
        rng.shuffle(tr_fake)
        rng.shuffle(va_real)
        rng.shuffle(va_fake)

        tr_limit = min(len(tr_real), len(tr_fake))
        if max_train_per_class is not None:
            tr_limit = min(tr_limit, max_train_per_class)

        va_limit = min(len(va_real), len(va_fake))
        if max_val_per_class is not None:
            va_limit = min(va_limit, max_val_per_class)

        train_samples = [(p, 0) for p in tr_real[:tr_limit]] + [(p, 1) for p in tr_fake[:tr_limit]]
        val_samples = [(p, 0) for p in va_real[:va_limit]] + [(p, 1) for p in va_fake[:va_limit]]

        rng.shuffle(train_samples)
        rng.shuffle(val_samples)
        return train_samples, val_samples

    # [케이스 B] 단일 루트 아래에 Real / Fake 폴더만 있는 경우 (자동 8:2 분할)
    print(f"[데이터셋] 단일 폴더 구조 감지 -> '{data_root}'에서 8:2 자동 분할을 수행합니다.")
    real_files = _gather_class_files(data_root, "real")
    fake_files = _gather_class_files(data_root, "fake")

    if not real_files or not fake_files:
        raise FileNotFoundError(
            f"'{data_root}' 경로에서 Real 또는 Fake 이미지를 찾을 수 없습니다. "
            "폴더 경로(DATA_DIR)가 정확한지 확인하세요."
        )

    rng.shuffle(real_files)
    rng.shuffle(fake_files)

    total_limit = min(len(real_files), len(fake_files))
    if max_train_per_class is not None and max_val_per_class is not None:
        total_limit = min(total_limit, max_train_per_class + max_val_per_class)

    all_samples = [(p, 0) for p in real_files[:total_limit]] + [(p, 1) for p in fake_files[:total_limit]]
    rng.shuffle(all_samples)

    split_idx = int(0.8 * len(all_samples))
    return all_samples[:split_idx], all_samples[split_idx:]


# ==============================================================================
# [2] 공통 모델 학습 및 검증 루프 함수 [각주 3, 각주 4]
# ==============================================================================
def train_single_model(model_name, model, train_loader, val_loader, device, epochs=6, lr=1e-4):
    """
    지정된 모델에 맞춰 학습 및 검증을 수행하고, 최고 검증 정확도(Val Acc) 달성 시 가중치를 저장합니다.
    """
    print(f"\n==========================================")
    print(f" ▶ [{model_name}] 모델 학습 개시 (총 {epochs} Epochs, 초기 lr={lr})")
    print(f"==========================================")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_acc = 0.0
    os.makedirs("saved_models", exist_ok=True)
    save_path = os.path.join("saved_models", f"best_{model_name}.pth")

    for epoch in range(1, epochs + 1):
        # (A) 학습 루프
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for rgb_batch, dct_batch, labels in train_loader:
            rgb_batch = rgb_batch.to(device, non_blocking=True)
            dct_batch = dct_batch.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()

            if model_name == "Spatial":
                outputs = model(rgb_batch)
            elif model_name == "Frequency":
                outputs = model(dct_batch)
            elif model_name == "DualStream":
                outputs = model(rgb_batch, dct_batch)

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += torch.sum(preds == labels).item()
            train_total += labels.size(0)

        scheduler.step()

        # (B) 검증 루프
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0

        with torch.no_grad():
            for rgb_batch, dct_batch, labels in val_loader:
                rgb_batch = rgb_batch.to(device, non_blocking=True)
                dct_batch = dct_batch.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                if model_name == "Spatial":
                    outputs = model(rgb_batch)
                elif model_name == "Frequency":
                    outputs = model(dct_batch)
                elif model_name == "DualStream":
                    outputs = model(rgb_batch, dct_batch)

                loss = criterion(outputs, labels)
                val_loss += loss.item() * labels.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += torch.sum(preds == labels).item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total
        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Acc: {train_correct/train_total:.4f} | "
            f"Val Acc: {val_acc:.4f} | Val Loss: {val_loss/val_total:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  └─ 최적 가중치 갱신 완료 -> {save_path} (Best Val Acc: {best_acc:.4f})")

    return save_path


# ==============================================================================
# [3] 메인 실행부: Deepfake and Real Images 단독 학습 파이프라인 [각주 2, 각주 5]
# ==============================================================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"학습 연산 장치: {device}")

    # Deepfake and Real Images 데이터셋 압축을 푼 폴더 경로로 지정하세요.
    # 예: "./extracted_data" 또는 "./extracted_data/Dataset"
    DATA_DIR = "./extracted_data"

    # 1. Deepfake and Real Images 데이터셋 1:1 균형 로드
    #    - 전체 데이터(약 14만 장)를 모두 쓰려면 max_train_per_class=None, max_val_per_class=None 으로 변경
    train_samples, val_samples = load_deepfake_and_real_dataset(
        data_root=DATA_DIR,
        max_train_per_class=15000,  # 학습용 Real 15,000장 + Fake 15,000장 = 총 30,000장
        max_val_per_class=3000,     # 검증용 Real 3,000장 + Fake 3,000장 = 총 6,000장
        seed=42,
    )
    print(f"최종 데이터 구성 -> 학습셋: {len(train_samples)}장 | 검증셋: {len(val_samples)}장")

    # 2. 공간(RGB) 전처리 (추론 서버 main.py와 100% 동일 규격)
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 3. 학습셋에는 JPEG 압축 증강(50%)을 적용해 카카오톡 등 메신저 전송 화질에 대비하고,
    #    검증셋은 원본 화질 그대로 평가
    train_ds = DeepfakePreprocessingDataset(
        train_samples, transform=transform, is_train=True, jpeg_prob=0.5
    )
    val_ds = DeepfakePreprocessingDataset(
        val_samples, transform=transform, is_train=False
    )

    # 4. DataLoader 구성 (RTX 3060 노트북 기준 batch_size=32) [각주 5]
    num_workers = 0 if os.name == "nt" else 4
    train_loader = DataLoader(
        train_ds, batch_size=32, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=32, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    # [모델 1] SpatialCNNDetector (EfficientNet-B0 RGB 분석 -> 6 Epochs)
    spatial_model = SpatialCNNDetector(num_classes=2).to(device)
    train_single_model("Spatial", spatial_model, train_loader, val_loader, device, epochs=6, lr=1e-4)

    # [모델 2] FrequencyNoiseDetector (4층 경량 CNN DCT 분석 -> 12 Epochs, lr=3e-4)
    freq_model = FrequencyNoiseDetector(in_channels=1, num_classes=2).to(device)
    train_single_model("Frequency", freq_model, train_loader, val_loader, device, epochs=12, lr=3e-4)

    # [모델 3] DualStreamDeepfakeDetector (RGB + DCT 융합 분석 -> 6 Epochs)
    dual_model = DualStreamDeepfakeDetector(num_classes=2).to(device)
    train_single_model("DualStream", dual_model, train_loader, val_loader, device, epochs=6, lr=1e-4)ㄷ
