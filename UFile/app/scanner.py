# app/scanner.py
import os
import torch
from transformers import pipeline

# TensorFlow 불필요 경고 제거
os.environ["TRANSFORMERS_NO_TF"] = "1"

# On-Device GPU 가속 인프라 자동 체크 (CUDA 사용 가능 시 0번 GPU 사용, 없을 시 CPU)
device = 0 if torch.cuda.is_available() else -1

print(f"🔄 [U-File AI] CLIP Pipeline 적재 중... (배정 장치: {'GPU' if device == 0 else 'CPU'})")

# 로컬 메모리에 CLIP 모델 싱글톤 적재
_classifier = pipeline(
    task="zero-shot-image-classification",
    model="openai/clip-vit-base-patch32",
    device=device
)

print("✅ [U-File AI] Model load completed.")

def scan_image(image_path: str, candidates: list[str]) -> tuple[str, float]:
    """
    [기능] 이미지 1장 경로와 후보 자연어 클래스를 받아 
    코사인 유사도가 가장 높은 Top-1 클래스명과 신뢰도(Confidence) 점수를 반환합니다.
    """
    if not candidates:
        # 가변 후보군 예외 대비용 기본값 설정
        candidates = ["landscape", "document or receipt", "person", "animal", "object"]
        
    out = _classifier(image_path, candidate_labels=candidates)
    top = out[0]
    return top["label"], float(top["score"])