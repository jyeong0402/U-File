# app/service.py
from dataclasses import dataclass
from pathlib import Path
import shutil
import logging
from typing import List, Optional, Tuple, Dict, Any
from .config import IMAGE_EXTS

logger = logging.getLogger(__name__)

@dataclass
class ItemResult:
    index: int
    total: int
    filename: str
    src_path: str
    raw_label: Optional[str] = None
    score: float = 0.0
    final_label: Optional[str] = None
    decision_reason: Optional[str] = None
    saved_name: Optional[str] = None
    status: str = "fail"
    error: Optional[str] = None

class ClassificationService:
    def __init__(self, scanner_module,
                 high_threshold: float = 0.75, mid_threshold: float = 0.55,
                 review_label: str = "review", unknown_label: str = "unknown"):
        self.scanner = scanner_module
        self.high = float(high_threshold)
        self.mid = float(mid_threshold)
        self.review_label = review_label
        self.unknown_label = unknown_label

    def run_folder(self, input_dir: str, output_dir: str, candidates: List[str], dry_run: bool = False) -> List[ItemResult]:
        files = self._collect_images(input_dir)
        total = len(files)
        results: List[ItemResult] = []

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        for i, img in enumerate(files, start=1):
            res = ItemResult(index=i, total=total, filename=img.name, src_path=str(img))
            step = "init"
            try:
                # 1) AI 분류 (scanner의 scan_image 인터페이스 맞춤 연동)
                step = "scan"
                raw_label, score = self.scanner.scan_image(str(img), candidates)
                res.raw_label = raw_label
                res.score = float(score)

                # 2) 정책 결정
                step = "decide"
                final_label, reason = self._decide_label(raw_label, res.score)
                res.final_label = final_label
                res.decision_reason = reason

                # 3) 내장 물리적 파일 재배치 및 가공 저장
                step = "save"
                if not dry_run:
                    # Windows OS 예약 문자 필터링 및 이름 가공
                    # 포맷: {최종라벨}_{확률(%)}_{원본파일명}
                    score_pct = int(res.score * 100)
                    safe_filename = f"{final_label}_{score_pct}_{img.name}"
                    for char in '<>:"/\\|?*':
                        safe_filename = safe_filename.replace(char, "_")

                    target_dir = out_path / final_label
                    target_dir.mkdir(parents=True, exist_ok=True)
                    final_dest = target_dir / safe_filename

                    # 파일 복사 이동 처리 (shutil)
                    shutil.copy(str(img), str(final_dest))
                    res.saved_name = safe_filename
                else:
                    res.saved_name = img.name

                res.status = "success"

            except Exception as e:
                res.status = "fail"
                res.error = f"[{step}] {type(e).__name__}: {e}"
                logger.error(f"Fail at step={step} | file={img} | error={e}", exc_info=True)

            results.append(res)
        return results

    def _collect_images(self, input_dir: str) -> List[Path]:
        p = Path(input_dir)
        if not p.exists():
            raise FileNotFoundError(f"INPUT_DIR not found: {input_dir}")
        if not p.is_dir():
            raise NotADirectoryError(f"INPUT_DIR is not a directory: {input_dir}")
        files = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
        return sorted(files)

    def _decide_label(self, raw_label: str, score: float) -> Tuple[str, str]:
        """
        3단계 의사결정 분기 정책
        """
        if score >= self.high:
            return raw_label, "high_conf_ok"
        if score >= self.mid:
            return self.review_label, "mid_conf_to_review"
        return self.unknown_label, "low_conf_to_unknown"