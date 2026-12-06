"""Script đánh giá Ablation Study khoa học (3 cấu hình song song trên cùng 1 tập test).

3 cấu hình đối chứng:
1. `baseline`         : Hệ thống cũ (Classic OCR + HybridNestedExtractor, không Wild Prep, không Zoom).
2. `wild_prep_vlm`    : Wild CV Preprocessing + Small VLM OCR (`allow_fallback=False`).
3. `agentic_vlm`      : Full Agentic Self-Correcting (Wild Prep + Small VLM + Validator-Guided Zoom, `allow_fallback=False`).

Ràng buộc nghiêm ngặt:
- Các cấu hình VLM BẮT BUỘC `allow_fallback=False` (tuyệt đối không fallback ngầm về Classic OCR làm sai lệch số liệu).
- Xuất đồng thời:
  - `ablation_summary.md`  : Bảng Markdown so sánh (Field F1, Exact Match TOTAL_COST, Latency, Giảm lỗi toán học, HITL Rate).
  - `ablation_summary.csv` : Bảng CSV để vẽ biểu đồ / mở Excel.
  - `ablation_details_<config>.jsonl`: Log chi tiết từng ảnh (`image_id`, `actual_engine_used`, `retry_count`,
    `rolled_back`, `needs_human_review`, `latency_s`).

Ví dụ chạy smoke test 5 ảnh trên máy thật:
    python scripts/run_ablation.py --dataset data/03_HoaDon_MoPhong_KiemThu_10Mau --limit 5 --vlm-model glm-ocr
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from receipt_extraction.config import config
from receipt_extraction.extraction.hybrid_extractor import HybridNestedExtractor
from receipt_extraction.ocr.base import BaseOCREngine
from receipt_extraction.ocr.factory import get_ocr_engine
from receipt_extraction.ocr.small_vlm_engine import SmallVLMOCREngine
from receipt_extraction.pipeline.agentic_loop import (
    AgenticLoopConfig,
    AgenticSelfCorrectingPipeline,
)
from receipt_extraction.schemas.receipt import ReceiptData, ValidationSeverity

_MATH_CODES = {
    "ITEM_MATH_MISMATCH",
    "ITEMS_SUM_SUBTOTAL_MISMATCH",
    "ITEMS_SUM_TOTAL_MISMATCH",
    "ARITHMETIC_MISMATCH_TOTAL",
    "MISSING_TOTAL_COST",
    "INVALID_TOTAL_COST_VALUE",
}

_CORE_FIELDS = ("seller_name", "seller_address", "timestamp", "total_cost")


def _norm_str(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip().replace("đ", "d").replace("Đ", "D")
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    return re.sub(r"[\s\.,:\-_/\(\)]+", "", s.lower())


def _parse_int_amount(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return int(round(val))
    digits = re.sub(r"[^\d]", "", str(val))
    return int(digits) if digits else None


def _is_field_match(field_name: str, pred_val: Any, gt_val: Any) -> bool:
    if field_name == "total_cost":
        p_int = _parse_int_amount(pred_val)
        g_int = _parse_int_amount(gt_val)
        return p_int is not None and g_int is not None and p_int == g_int
    p_norm = _norm_str(pred_val)
    g_norm = _norm_str(gt_val)
    if not p_norm or not g_norm:
        return False
    return (p_norm == g_norm) or (p_norm in g_norm) or (g_norm in p_norm)


def load_dataset_samples(dataset_path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Nạp danh sách mẫu `(image_id, image_path, ground_truth)` từ thư mục ảnh+json hoặc file manifest JSON/JSONL."""
    samples: List[Dict[str, Any]] = []
    if dataset_path.is_file():
        if dataset_path.suffix.lower() == ".jsonl":
            for idx, line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                obj = json.loads(line)
                img_p = Path(obj["image_path"])
                if not img_p.is_absolute():
                    img_p = (dataset_path.parent / img_p).resolve()
                samples.append({
                    "image_id": str(obj.get("image_id") or img_p.stem or f"sample_{idx}"),
                    "image_path": img_p,
                    "ground_truth": obj.get("ground_truth") or obj.get("data") or {},
                })
        else:
            raw = json.loads(dataset_path.read_text(encoding="utf-8"))
            items = raw if isinstance(raw, list) else raw.get("samples", [])
            for idx, obj in enumerate(items):
                img_p = Path(obj["image_path"])
                if not img_p.is_absolute():
                    img_p = (dataset_path.parent / img_p).resolve()
                samples.append({
                    "image_id": str(obj.get("image_id") or img_p.stem or f"sample_{idx}"),
                    "image_path": img_p,
                    "ground_truth": obj.get("ground_truth") or obj.get("data") or {},
                })
    elif dataset_path.is_dir():
        img_files = sorted(
            [p for p in dataset_path.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        )
        for img_p in img_files:
            gt_path = img_p.with_suffix(".json")
            gt_data: Dict[str, Any] = {}
            if gt_path.exists():
                try:
                    loaded = json.loads(gt_path.read_text(encoding="utf-8"))
                    gt_data = loaded.get("ground_truth", loaded.get("data", loaded)) if isinstance(loaded, dict) else {}
                except Exception:
                    gt_data = {}
            samples.append({
                "image_id": img_p.stem,
                "image_path": img_p,
                "ground_truth": gt_data,
            })
    else:
        raise FileNotFoundError(f"Không tìm thấy đường dẫn dataset: {dataset_path}")

    if limit is not None and limit > 0:
        samples = samples[:limit]
    return samples


def compute_ablation_metrics(
    records: Sequence[Dict[str, Any]],
    baseline_math_error_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """Tính chuẩn các chỉ số khoa học cho 1 cấu hình Ablation."""
    n = len(records)
    if n == 0:
        return {
            "num_samples": 0,
            "field_f1_pct": 0.0,
            "exact_match_total_cost_pct": 0.0,
            "mean_latency_sec": 0.0,
            "math_error_rate_pct": 0.0,
            "math_error_reduction_pct": 0.0,
            "hitl_rate_pct": 0.0,
            "avg_retries": 0.0,
            "rollback_count": 0,
        }

    tp = fp = fn = 0
    total_em_hits = 0
    total_gt_present = 0
    math_errors = 0
    hitl_count = 0
    latencies: List[float] = []
    retries_sum = 0
    rollbacks_sum = 0

    for rec in records:
        pred = rec.get("prediction") or {}
        gt = rec.get("ground_truth") or {}

        for fname in _CORE_FIELDS:
            p_val = pred.get(fname)
            g_val = gt.get(fname)
            if g_val is None and fname == "seller_name":
                g_val = gt.get("SELLER")
            elif g_val is None and fname == "seller_address":
                g_val = gt.get("SELLER_ADDRESS")
            elif g_val is None and fname == "timestamp":
                g_val = gt.get("TIMESTAMP")
            elif g_val is None and fname == "total_cost":
                g_val = gt.get("TOTAL_COST")

            has_gt = g_val is not None and str(g_val).strip() != ""
            has_pred = p_val is not None and str(p_val).strip() != ""

            if has_gt and has_pred:
                if _is_field_match(fname, p_val, g_val):
                    tp += 1
                else:
                    fp += 1
                    fn += 1
            elif has_pred and not has_gt:
                fp += 1
            elif has_gt and not has_pred:
                fn += 1

            if fname == "total_cost" and has_gt:
                total_gt_present += 1
                if has_pred and _is_field_match("total_cost", p_val, g_val):
                    total_em_hits += 1

        if rec.get("has_math_error"):
            math_errors += 1
        if rec.get("needs_human_review"):
            hitl_count += 1
        latencies.append(float(rec.get("latency_s", 0.0)))
        retries_sum += int(rec.get("retry_count", 0))
        rollbacks_sum += int(rec.get("rolled_back_count", 0))

    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    field_f1 = (2.0 * precision * recall / (precision + recall)) * 100.0 if (precision + recall) > 0 else 0.0
    em_total = (total_em_hits / float(total_gt_present) * 100.0) if total_gt_present > 0 else 0.0
    math_err_rate = (math_errors / float(n)) * 100.0
    hitl_rate = (hitl_count / float(n)) * 100.0
    mean_lat = sum(latencies) / float(n)

    if baseline_math_error_rate is None:
        math_reduction = 0.0
    elif baseline_math_error_rate > 0.0:
        math_reduction = ((baseline_math_error_rate - math_err_rate) / baseline_math_error_rate) * 100.0
    else:
        math_reduction = 0.0

    return {
        "num_samples": n,
        "field_f1_pct": round(field_f1, 2),
        "exact_match_total_cost_pct": round(em_total, 2),
        "mean_latency_sec": round(mean_lat, 3),
        "math_error_rate_pct": round(math_err_rate, 2),
        "math_error_reduction_pct": round(math_reduction, 2),
        "hitl_rate_pct": round(hitl_rate, 2),
        "avg_retries": round(retries_sum / float(n), 2),
        "rollback_count": rollbacks_sum,
    }


def build_ablation_pipeline(
    config_name: str,
    vlm_model: str = "glm-ocr",
    vlm_backend: str = "ollama",
    allow_vlm_fallback: bool = False,
    baseline_ocr_engine: Optional[BaseOCREngine] = None,
    vlm_ocr_engine: Optional[BaseOCREngine] = None,
    extractor_factory: Optional[Callable[[], Any]] = None,
) -> AgenticSelfCorrectingPipeline:
    """Khởi tạo pipeline cho từng cấu hình Ablation.

    BẮT BUỘC `allow_vlm_fallback=False` cho các cấu hình VLM để không bao giờ fallback ngầm.
    """
    cfg = config_name.lower().strip()
    ext = extractor_factory() if extractor_factory else HybridNestedExtractor()

    if cfg == "baseline":
        ocr_eng = baseline_ocr_engine or get_ocr_engine(config.ocr.engine, fallback_to_tesseract=True)
        return AgenticSelfCorrectingPipeline(
            ocr_engine=ocr_eng,
            extractor=ext,
            loop_config=AgenticLoopConfig(
                mode="baseline",
                enable_wild_preprocessing=False,
                include_trace_images=False,
            ),
        )

    if cfg == "agentic_classic":
        ocr_eng = baseline_ocr_engine or get_ocr_engine(config.ocr.engine, fallback_to_tesseract=True)
        return AgenticSelfCorrectingPipeline(
            ocr_engine=ocr_eng,
            extractor=ext,
            loop_config=AgenticLoopConfig(
                mode="agentic_vlm",
                enable_wild_preprocessing=True,
                max_retries=config.agentic.agentic_max_retries,
                include_trace_images=False,
            ),
        )

    if allow_vlm_fallback:
        raise ValueError(
            "Ràng buộc thực nghiệm: run_ablation.py BẮT BUỘC allow_vlm_fallback=False cho mọi cấu hình VLM!"
        )

    vlm_eng = vlm_ocr_engine or SmallVLMOCREngine(
        model_name=vlm_model,
        backend=vlm_backend,
        allow_fallback=False,
    )
    # Bảo vệ kép nếu caller tự truyền vào SmallVLMOCREngine có allow_fallback=True
    if isinstance(vlm_eng, SmallVLMOCREngine) and vlm_eng.allow_fallback:
        raise ValueError(
            "SmallVLMOCREngine trong run_ablation.py phải đặt allow_fallback=False để chống fallback ngầm!"
        )

    if cfg == "wild_prep_vlm":
        return AgenticSelfCorrectingPipeline(
            ocr_engine=vlm_eng,
            extractor=ext,
            loop_config=AgenticLoopConfig(
                mode="vlm",
                enable_wild_preprocessing=True,
                include_trace_images=False,
            ),
        )

    if cfg == "agentic_vlm":
        return AgenticSelfCorrectingPipeline(
            ocr_engine=vlm_eng,
            extractor=ext,
            loop_config=AgenticLoopConfig(
                mode="agentic_vlm",
                enable_wild_preprocessing=True,
                max_retries=config.agentic.agentic_max_retries,
                include_trace_images=False,
            ),
        )

    raise ValueError(f"Cấu hình Ablation không hợp lệ: '{config_name}'. Hợp lệ: baseline, wild_prep_vlm, agentic_vlm.")


def run_ablation_study(
    samples: Sequence[Dict[str, Any]],
    output_dir: Path,
    vlm_model: str = "glm-ocr",
    vlm_backend: str = "ollama",
    configs_to_run: Sequence[str] = ("baseline", "wild_prep_vlm", "agentic_vlm"),
    pipeline_builder: Optional[Callable[[str], AgenticSelfCorrectingPipeline]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Chạy song song các cấu hình Ablation trên cùng tập mẫu và xuất Markdown + CSV + JSONL audit log."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_by_config: Dict[str, Dict[str, Any]] = {}
    baseline_math_rate: Optional[float] = None

    for cfg_name in configs_to_run:
        pipe = (
            pipeline_builder(cfg_name)
            if pipeline_builder is not None
            else build_ablation_pipeline(cfg_name, vlm_model=vlm_model, vlm_backend=vlm_backend, allow_vlm_fallback=False)
        )
        records: List[Dict[str, Any]] = []
        detail_lines: List[str] = []

        for smp in samples:
            img_id = smp["image_id"]
            img_path = Path(smp["image_path"])
            gt = smp.get("ground_truth") or {}

            t0 = time.time()
            run_out = pipe.run(img_path)
            elapsed = round(time.time() - t0, 4)

            res = run_out.result
            has_math_err = any(
                (iss.code in _MATH_CODES) and iss.severity in (ValidationSeverity.ERROR, ValidationSeverity.WARNING)
                for iss in res.validation_issues
            )
            audit_entry = {
                "config": cfg_name,
                "image_id": img_id,
                "actual_engine_used": res.metadata.actual_engine_used or res.metadata.ocr_engine,
                "retry_count": res.metadata.retry_count,
                "rolled_back": run_out.best_state_rollbacks > 0,
                "rolled_back_count": run_out.best_state_rollbacks,
                "needs_human_review": res.metadata.needs_human_review,
                "has_math_error": has_math_err,
                "latency_s": elapsed,
                "total_cost_pred": res.data.total_cost,
                "total_cost_gt": gt.get("total_cost", gt.get("TOTAL_COST")),
            }
            detail_lines.append(json.dumps(audit_entry, ensure_ascii=False))
            records.append({
                **audit_entry,
                "prediction": res.data.model_dump(),
                "ground_truth": gt,
            })

        detail_path = output_dir / f"ablation_details_{cfg_name}.jsonl"
        detail_path.write_text("\n".join(detail_lines) + ("\n" if detail_lines else ""), encoding="utf-8")

        metrics = compute_ablation_metrics(records, baseline_math_error_rate=baseline_math_rate)
        if cfg_name == "baseline":
            baseline_math_rate = metrics["math_error_rate_pct"]
        summary_by_config[cfg_name] = metrics

    # Xuất CSV tổng hợp
    csv_path = output_dir / "ablation_summary.csv"
    fieldnames = [
        "config",
        "num_samples",
        "field_f1_pct",
        "exact_match_total_cost_pct",
        "mean_latency_sec",
        "math_error_rate_pct",
        "math_error_reduction_pct",
        "hitl_rate_pct",
        "avg_retries",
        "rollback_count",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for cfg_name, m in summary_by_config.items():
            writer.writerow({"config": cfg_name, **m})

    # Xuất Markdown tổng hợp
    md_lines = [
        "# Báo cáo Ablation Study — Agentic Self-Correcting Document AI",
        "",
        f"- **Số mẫu kiểm thử:** `{len(samples)}`",
        f"- **VLM Model:** `{vlm_model}` (`allow_fallback=False`)",
        "",
        "| Cấu hình (`Config`) | Field F1 (%) ↑ | Exact Match `TOTAL_COST` (%) ↑ | Latency (s/ảnh) ↓ | Math Error Rate (%) ↓ | Giảm lỗi toán học (%) ↑ | HITL Rate (%) ↓ | Avg Retries | Rollbacks |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cfg_name, m in summary_by_config.items():
        md_lines.append(
            f"| `{cfg_name}` | `{m['field_f1_pct']:.2f}%` | `{m['exact_match_total_cost_pct']:.2f}%` | "
            f"`{m['mean_latency_sec']:.3f}s` | `{m['math_error_rate_pct']:.2f}%` | "
            f"`{m['math_error_reduction_pct']:+.2f}%` | `{m['hitl_rate_pct']:.2f}%` | "
            f"`{m['avg_retries']:.2f}` | `{m['rollback_count']}` |"
        )

    md_path = output_dir / "ablation_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return summary_by_config


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Chạy Ablation Study 3 cấu hình cho Vietnamese Receipt Document AI.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=config.paths.synthetic_test_10_dir,
        help="Đường dẫn thư mục ảnh+JSON hoặc file manifest .json/.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.paths.experiments_dir / "ablation_agentic_2026",
        help="Thư mục lưu bảng Markdown, CSV và log chi tiết .jsonl",
    )
    parser.add_argument("--limit", type=int, default=None, help="Giới hạn N ảnh để smoke test nhanh")
    parser.add_argument("--vlm-model", type=str, default=config.agentic.vlm_model, help="Tên Small VLM model (vd: glm-ocr, paddleocr-vl-1.6)")
    parser.add_argument("--vlm-backend", type=str, default=config.agentic.vlm_backend, help="Backend VLM (ollama | openai_compatible | vllm)")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["baseline", "wild_prep_vlm", "agentic_vlm"],
        help="Danh sách cấu hình cần chạy (mặc định: baseline wild_prep_vlm agentic_vlm; có thể chọn thêm agentic_classic)",
    )
    args = parser.parse_args(argv)

    samples = load_dataset_samples(args.dataset, limit=args.limit)
    if not samples:
        print(f"[ERROR] Không tìm thấy mẫu ảnh nào trong: {args.dataset}")
        return 1

    print(f"[Ablation] Bắt đầu đánh giá {len(samples)} ảnh | Configs={args.configs} | VLM={args.vlm_model} (allow_fallback=False)")
    summary = run_ablation_study(
        samples=samples,
        output_dir=args.output_dir,
        vlm_model=args.vlm_model,
        vlm_backend=args.vlm_backend,
        configs_to_run=args.configs,
    )
    print(f"[Ablation] Hoàn tất! Kết quả lưu tại: {args.output_dir}")
    for cfg_name, m in summary.items():
        print(
            f"  - {cfg_name:14s} | F1={m['field_f1_pct']:6.2f}% | EM_Total={m['exact_match_total_cost_pct']:6.2f}% "
            f"| MathErr={m['math_error_rate_pct']:5.2f}% | HITL={m['hitl_rate_pct']:5.2f}% | Lat={m['mean_latency_sec']:.3f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
