# app/main.py
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, Depends, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import uuid
import shutil
from pathlib import Path
from datetime import datetime
from sqlalchemy.orm import Session

from .database import engine, Base, SessionLocal, get_db
from .models import TaskLog, FileHistory
from .config import INPUT_DIR, OUTPUT_DIR, HIGH_THRESHOLD, MID_THRESHOLD, REVIEW_LABEL, UNKNOWN_LABEL, IMAGE_EXTS
from . import scanner
from .service import ClassificationService

# [1단계] 데이터베이스 테이블 원자적 자동 동기화 구축
Base.metadata.create_all(bind=engine)

# [2단계] FastAPI 앱 인스턴스화
app = FastAPI(title="U-File 온디바이스 AI 파일 분류 시스템 API")

# [3단계] CORS 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# [백그라운드 스레드에서 무겁게 돌아갈 AI 백본 워커 함수]
def async_ai_classification_worker(task_id: str, temp_files_info: List[tuple], db: Session):
    try:
        # DB 상태 queued -> processing 변경
        task_record = db.query(TaskLog).filter(TaskLog.task_id == task_id).first()
        if task_record:
            task_record.job_status = "processing"
            db.commit()

        # 분류 서비스 초기화
        service = ClassificationService(
            scanner_module=scanner,
            high_threshold=HIGH_THRESHOLD,
            mid_threshold=MID_THRESHOLD,
            review_label=REVIEW_LABEL,
            unknown_label=UNKNOWN_LABEL
        )

        # 도메인 타깃 후보 자연어 셋업
        candidates = ["landscape", "receipt", "cat", "dog", "screenshot", "receipt document"]

        for temp_path_str, original_name in temp_files_info:
            temp_path = Path(temp_path_str)
            if not temp_path.exists():
                continue

            # 1단계 파일 단위 AI 분류 및 물리 배치
            # 임시 폴더 내 단일 파일의 격리를 수행하기 위해 input_dir를 temp 파일 위치로 조준
            single_result_list = service.run_folder(
                input_dir=str(temp_path.parent),
                output_dir=str(OUTPUT_DIR),
                candidates=candidates,
                dry_run=False
            )

            # 해당 파일에 대한 결과 필터링 및 DB 적재
            for item in single_result_list:
                if item.filename == temp_path.name:
                    history = FileHistory(
                        task_id=task_id,
                        file_original_name=original_name,
                        file_new_name=item.saved_name or original_name,
                        file_label=item.raw_label or "unknown",
                        file_confidence=item.score,
                        file_status=item.status,
                        file_mode="normal",
                        file_save_path=str(Path(OUTPUT_DIR) / (item.final_label or UNKNOWN_LABEL))
                    )
                    db.add(history)
                    break

            # 처리가 끝난 임시 원본 버퍼 파일 안전 삭제
            try:
                temp_path.unlink()
            except Exception:
                pass

        # 최종 가용성 성공 종결 마감
        task_record.job_status = "completed"
        db.commit()

    except Exception as e:
        db.rollback()
        task_record = db.query(TaskLog).filter(TaskLog.task_id == task_id).first()
        if task_record:
            task_record.job_status = "failed"
            task_record.memo = f"AI 처리 엔진 실패 로그: {str(e)}"
            db.commit()
    finally:
        db.close()


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "message": "On-Device U-File 서버 및 SQLite 데이터베이스가 정상 구동 중입니다."
    }


@app.post("/api/upload")
async def upload_images(
    background_tasks: BackgroundTasks, 
    files: List[UploadFile] = File(...), 
    db: Session = Depends(get_db)
):
    # 파일 확장자 사전 차단 검증
    for file in files:
        suffix = Path(file.filename).suffix.lower()
        if suffix not in IMAGE_EXTS:
            raise HTTPException(status_code=400, detail=f"지원하지 않는 이미지 규격입니다: {file.filename}")

    task_id = f"task_{uuid.uuid4().hex[:8]}"
    INPUT_DIR.mkdir(parents=True, exist_ok=True)

    temp_files_info = []
    # 업로드 버퍼 청크를 로컬 input 디렉토리에 고유 식별 명칭으로 임시 적재
    for file in files:
        temp_file_path = INPUT_DIR / f"temp_{uuid.uuid4().hex}_{file.filename}"
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        temp_files_info.append((str(temp_file_path), file.filename))

    # 데이터베이스에 상태 기록 선점 등록 (queued)
    new_task = TaskLog(
        task_id=task_id,
        start_time=datetime.now(),
        total_files=len(files),
        job_status="queued",
        applied_threshold=HIGH_THRESHOLD,
        memo="온디바이스 큐 적재 완료"
    )
    db.add(new_task)
    db.commit()

    # 독립 스레드 기반 BackgroundTasks 가동하여 FastAPI 논블로킹 즉시 응답 실현
    # 세션 충돌 방지를 위해 새로운 SessionLocal을 독립적으로 주입
    background_tasks.add_task(async_ai_classification_worker, task_id, temp_files_info, SessionLocal())

    return {
        "task_id": task_id,
        "status": "queued",
        "total_files": len(files),
        "message": "AI 분류 작업이 비동기 큐에 접수되었습니다."
    }


@app.get("/api/status")
def get_task_status(task_id: str, db: Session = Depends(get_db)):
    task = db.query(TaskLog).filter(TaskLog.task_id == task_id).first()
    if not task:
        raise HTTPException(status_code=404, detail="해당 작업의 세션 로그 정보를 찾을 수 없습니다.")

    # 하위 일치 상세 파일 원장 카운트 집계
    success_count = db.query(FileHistory).filter(FileHistory.task_id == task_id, FileHistory.file_status == "success").count()
    review_count = db.query(FileHistory).filter(FileHistory.task_id == task_id, FileHistory.file_status == "review").count()
    unknown_count = db.query(FileHistory).filter(FileHistory.task_id == task_id, FileHistory.file_status == "fail").count()

    current_index = success_count + review_count + unknown_count
    progress_percent = (current_index / task.total_files) * 100 if task.total_files > 0 else 0.0

    return {
        "task_id": task_id,
        "total": task.total_files,
        "current_index": current_index,
        "progress_percent": round(progress_percent, 1),
        "success_count": success_count,
        "fail_count": unknown_count,
        "review_count": review_count,
        "status": task.job_status,
        "memo": task.memo
    }

# 정적 웹 호스팅 마운트 (가장 하단 유지)
app.mount("/", StaticFiles(directory="static", html=True), name="static")