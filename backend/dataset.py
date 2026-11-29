import io
import os
import glob
import random
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


# ==============================================================================
# [1] 주파수 영역 변환 함수 (2D DCT + 0~1 Min-Max 정규화) [각주 1]
# ==============================================================================
def generate_dct_frequency_map(img_np, target_size=(256, 256)):
    """
    RGB 이미지 배열을 받아 2D DCT 주파수 맵([1, H, W] Float Tensor)으로 변환합니다.
    - 추론 서버(main.py)에서 동일 함수를 import하여 학습-추론 불일치(Training-Serving Skew)를 방지합니다.

    :param img_np: (H, W, 3) 크기의 RGB NumPy 배열
    :param target_size: 변환할 고정 해상도 (가로, 세로)
    :return: [0.0, 1.0] 범위로 정규화된 [1, 256, 256] 32비트 실수 텐서
    """
    # 1. 입력 이미지 크기를 256x256으로 통일하여 주파수 격자 해상도 기준 일치
    img_resized = cv2.resize(img_np, target_size)

    # 2. 색상 정보 대신 휘도(밝기) 성분의 고주파 패턴만 분석하기 위해 1채널 흑백 변환
    gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)
    gray_float = np.float32(gray)

    # 3. 2차원 이산 코사인 변환(2D DCT) 수행: 좌상단(저주파) -> 우하단(고주파) 에너지 분포 추출
    dct_coefficients = cv2.dct(gray_float)

    # 4. 저주파(직류 성분)와 고주파 간의 극심한 값 편차를 압축하기 위해 log(1 + |x|) 적용
    dct_log = np.log1p(np.abs(dct_coefficients))

    # 5. 이미지별 밝기·대비 차이를 제거하기 위해 최솟값·최댓값 기준 [0.0, 1.0] Min-Max 정규화
    min_val, max_val = np.min(dct_log), np.max(dct_log)
    if max_val - min_val > 1e-6:
        dct_norm = (dct_log - min_val) / (max_val - min_val)
    else:
        dct_norm = np.zeros_like(dct_log)

    # 6. PyTorch Conv2d 입력 규격([Channels, Height, Width])에 맞춰 0번 축에 채널 차원 추가
    return torch.tensor(dct_norm, dtype=torch.float32).unsqueeze(0)


# ==============================================================================
# [2] 인메모리 JPEG 압축 증강 함수 (메신저 재압축 내성 확보) [각주 2]
# ==============================================================================
def apply_random_jpeg_compression(pil_image, quality_range=(60, 90), p=0.5):
    """
    지정된 확률(p)로 메모리 버퍼(BytesIO) 상에서 이미지를 JPEG 포맷으로 재인코딩합니다.
    - 카카오톡 등 메신저 전송 시 발생하는 8x8 블록 손실 압축 노이즈를 학습 과정에 모사합니다.

    :param pil_image: 원본 RGB PIL.Image 객체
    :param quality_range: JPEG 압축 품질 범위 (60: 강한 압축 ~ 90: 약한 압축)
    :param p: 압축 증강을 적용할 확률 (기본값 0.5 = 50%)
    :return: 압축이 적용되었거나 원본 상태인 RGB PIL.Image 객체
    """
    if random.random() > p:
        return pil_image

    quality = random.randint(quality_range[0], quality_range[1])
    buffer = io.BytesIO()
    # 디스크 I/O 병목 없이 RAM 상에서 즉시 JPEG 인코딩/디코딩 수행
    pil_image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


# ==============================================================================
# [3] 학습/검증 분리가 가능한 커스텀 Dataset 클래스 [각주 3]
# ==============================================================================
class DeepfakePreprocessingDataset(Dataset):
    """
    (image_path, label) 튜플 리스트를 받아 공간(RGB) 텐서와 주파수(2D DCT) 텐서를 동시 생성합니다.
    - is_train=True 일 때만 JPEG 압축 증강을 활성화하고, 검증(is_train=False) 시에는 원본을 유지합니다.
    """
    def __init__(self, samples, transform=None, is_train=True, jpeg_prob=0.5):
        super().__init__()
        self.samples = samples
        self.transform = transform
        self.is_train = is_train
        self.jpeg_prob = jpeg_prob

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        # RGBA(투명 배경)나 Grayscale 이미지를 3채널 RGB로 통일
        pil_image = Image.open(path).convert("RGB")

        # [핵심] 학습 단계에서만 Real/Fake 양쪽 클래스 모두에 동일 확률로 JPEG 압축 적용
        # -> 모델이 "JPEG 압축 노이즈 = 무조건 가짜"로 오인하는 편향 방지
        if self.is_train:
            pil_image = apply_random_jpeg_compression(
                pil_image, quality_range=(60, 90), p=self.jpeg_prob
            )

        # 1) 공간 영역(Spatial) 전처리: Resize -> ToTensor -> ImageNet Normalize
        if self.transform:
            rgb_tensor = self.transform(pil_image)
        else:
            rgb_tensor = transforms.ToTensor()(pil_image)

        # 2) 주파수 영역(Frequency) 전처리: 압축 열화가 반영된 이미지로부터 2D DCT 맵 추출
        img_np = np.array(pil_image)
        dct_tensor = generate_dct_frequency_map(img_np, target_size=(256, 256))

        return rgb_tensor, dct_tensor, torch.tensor(label, dtype=torch.long)


# ==============================================================================
# [4] 1:1 클래스 균형 샘플 수집 유틸리티 [각주 4]
# ==============================================================================
def collect_balanced_samples(root_dir, max_per_class=None, seed=42):
    """
    root_dir/real (라벨 0)과 root_dir/fake (라벨 1) 폴더에서 이미지 경로를 수집한 뒤,
    두 클래스의 샘플 개수를 정확히 1:1 비율로 맞춰 셔플된 리스트를 반환합니다.

    :param root_dir: real/ 및 fake/ 하위 폴더를 포함하는 데이터셋 루트 경로
    :param max_per_class: 클래스당 최대 샘플링 개수 (None이면 적은 쪽 클래스 전체 개수 기준)
    :param seed: 재현 가능한 셔플을 위한 난수 시드
    :return: [(파일경로, 라벨), ...] 형태의 균형 샘플 리스트
    """
    valid_exts = ("*.jpg", "*.jpeg", "*.png", "*.webp")
    real_files, fake_files = [], []

    for ext in valid_exts:
        real_files.extend(glob.glob(os.path.join(root_dir, "real", ext)))
        fake_files.extend(glob.glob(os.path.join(root_dir, "fake", ext)))

    rng = random.Random(seed)
    rng.shuffle(real_files)
    rng.shuffle(fake_files)

    # 다수 클래스 편향 방지를 위해 적은 쪽 클래스 개수에 맞춰 언더샘플링
    limit = min(len(real_files), len(fake_files))
    if max_per_class is not None:
        limit = min(limit, max_per_class)

    samples = [(p, 0) for p in real_files[:limit]] + [(p, 1) for p in fake_files[:limit]]
    rng.shuffle(samples)
    return samples
