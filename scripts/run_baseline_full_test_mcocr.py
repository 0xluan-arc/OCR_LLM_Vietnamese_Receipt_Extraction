"""Chạy đánh giá OCR (kiểm tra EXIF + Auto-Orient 90) và Baseline KIE (RegexBaseline vs Qwen2.5-1.5B Zero-shot)
trên toàn bộ tập Test sạch MC-OCR 2021 (splits_70_10_20.json) — 100% dữ liệu thật, Zero Mock.

Xuất báo cáo ra:
- experiments/baseline_full_test_mcocr.md
- experiments/baseline_full_test_mcocr.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from receipt_extraction.extraction.llm_extractor import LLMExtractor
from receipt_extraction.extraction.regex_baseline import RegexBaselineExtractor
from receipt_extraction.ocr.factory import get_ocr_engine
from receipt_extraction.preprocess.preprocessor import PreprocessOptions, preprocess_receipt_image
from receipt_extraction.schemas.receipt import ReceiptData

MCOCR_4_FIELDS = ("seller_name", "seller_address", "timestamp", "total_cost")


def _norm_str(val: Any) -> str:
    if val is None:
        return ""
    return " ".join(str(val).strip().lower().split())


def _is_field_match(field: str, pred_val: Any, gt_val: Any) -> bool:
    if field == "total_cost":
        try:
            return pred_val is not None and gt_val is not None and abs(int(pred_val) - int(gt_val)) <= 1000
        except Exception:
            return False
    p = _norm_str(pred_val)
    g = _norm_str(gt_val)
    if not p or not g:
        return False
    return p == g or g in p or p in g


def evaluate_predictions(preds: List[ReceiptData], gts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Tính Precision / Recall / F1 cho từng trường MC-OCR (chỉ đánh giá các trường GT có nhãn thật, bỏ qua dummy)."""
    stats: Dict[str, Dict[str, int]] = {f: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for f in MCOCR_4_FIELDS}

    for pred, gt in zip(preds, gts):
        for f in MCOCR_4_FIELDS:
            gt_val = gt.get(f)
            # Bỏ qua nhãn dummy placeholder "CỬA HÀNG BÁN LẺ VIỆT NAM" khi tính điểm thật
            if f == "seller_name" and _norm_str(gt_val) == "cửa hàng bán lẻ việt nam":
                gt_val = None
            pred_val = getattr(pred, f, None)

            if gt_val is not None and str(gt_val).strip() != "":
                stats[f]["support"] += 1
                if _is_field_match(f, pred_val, gt_val):
                    stats[f]["tp"] += 1
                else:
                    stats[f]["fn"] += 1
                    if pred_val is not None and str(pred_val).strip() != "":
                        stats[f]["fp"] += 1

    per_field: Dict[str, Dict[str, Any]] = {}
    tot_tp = tot_fp = tot_fn = 0
    for f, c in stats.items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_field[f] = {
            "support": c["support"],
            "tp": tp,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    micro_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    micro_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    return {
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "per_field": per_field,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy Baseline trên toàn bộ tập Test sạch MC-OCR 2021.")
    parser.add_argument("--ocr-engine", default="paddleocr", choices=["tesseract", "vietocr", "paddleocr"])
    parser.add_argument("--ollama-model", default="qwen2.5:1.5b-instruct")
    parser.add_argument("--ollama-url", default="http://localhost:11434/v1")
    parser.add_argument("--skip-llm", action="store_true", help="Chỉ chạy OCR + RegexBaseline nếu Ollama chưa bật.")
    parser.add_argument("--limit", type=int, default=0, help="Giới hạn số mẫu test (0 = chạy toàn bộ tập Test sạch).")
    args = parser.parse_args()

    split_path = PROJECT_ROOT / "data" / "04_DuLieu_DaChiaTap_Train_Val_Test" / "splits_70_10_20.json"
    img_dir = PROJECT_ROOT / "data" / "01_MC_OCR_2021_Chuan_CuocThi" / "images"

    splits = json.loads(split_path.read_text(encoding="utf-8"))
    test_ids: List[str] = list(splits["test"])
    if args.limit > 0:
        test_ids = test_ids[: args.limit]

    print(f"[INFO] Số mẫu Test sạch MC-OCR 2021 sẽ đánh giá: {len(test_ids)}")

    ocr_engine = get_ocr_engine(args.ocr_engine)
    ok, reason = ocr_engine.is_available()
    if not ok:
        print(f"[ERROR] OCR engine '{args.ocr_engine}' chưa sẵn sàng: {reason}", file=sys.stderr)
        sys.exit(1)

    prep_opts = PreprocessOptions(
        auto_orient_90=True,
        deskew=True,
        illumination_compensation=True,
        enhance_contrast=True,
        adaptive_threshold=False,
    )

    regex_ext = RegexBaselineExtractor()
    llm_ext: Optional[LLMExtractor] = None
    if not args.skip_llm:
        llm_ext = LLMExtractor(
            provider="ollama",
            model=args.ollama_model,
            base_url=args.ollama_url,
            adaptation_mode="zero_shot",
            enable_lss_retry=False,
        )

    gts: List[Dict[str, Any]] = []
    regex_preds: List[ReceiptData] = []
    llm_preds: List[ReceiptData] = []
    auto_rotated_count = 0
    ocr_empty_count = 0
    ocr_times: List[float] = []
    regex_times: List[float] = []
    llm_times: List[float] = []

    for idx, stem in enumerate(test_ids, start=1):
        img_path = img_dir / f"{stem}.jpg"
        gt_path = img_dir / f"{stem}.json"
        if not img_path.is_file() or not gt_path.is_file():
            continue

        gt_obj = json.loads(gt_path.read_text(encoding="utf-8"))
        gts.append(gt_obj)

        t0 = time.perf_counter()
        proc_img, meta, err = preprocess_receipt_image(img_path, options=prep_opts)
        if meta.get("coarse_rotation_deg"):
            auto_rotated_count += 1
        ocr_input = proc_img if proc_img is not None else img_path
        ocr_res = ocr_engine.recognize(ocr_input)
        ocr_times.append(time.perf_counter() - t0)
        if not (ocr_res.raw_text or "").strip():
            ocr_empty_count += 1

        t1 = time.perf_counter()
        r_data, _ = regex_ext.extract(ocr_res)
        regex_times.append(time.perf_counter() - t1)
        regex_preds.append(r_data)

        if llm_ext is not None:
            t2 = time.perf_counter()
            try:
                l_data, _ = llm_ext.extract(ocr_res)
            except Exception as exc:
                print(f"[WARN] LLM lỗi ở {stem}: {exc}", file=sys.stderr)
                l_data = ReceiptData()
            llm_times.append(time.perf_counter() - t2)
            llm_preds.append(l_data)

        if idx % 10 == 0 or idx == len(test_ids):
            print(f"  -> Đã xử lý {idx}/{len(test_ids)} hóa đơn (auto_rotated={auto_rotated_count}, ocr_empty={ocr_empty_count})", flush=True)

    regex_metrics = evaluate_predictions(regex_preds, gts)
    llm_metrics = evaluate_predictions(llm_preds, gts) if llm_ext is not None else None

    summary = {
        "num_test_samples": len(gts),
        "ocr_engine": args.ocr_engine,
        "auto_rotated_90_count": auto_rotated_count,
        "ocr_empty_count": ocr_empty_count,
        "avg_ocr_sec": round(sum(ocr_times) / max(1, len(ocr_times)), 4),
        "regex_baseline": {**regex_metrics, "avg_sec": round(sum(regex_times) / max(1, len(regex_times)), 4)},
        "llm_zero_shot": (
            {**llm_metrics, "model": args.ollama_model, "avg_sec": round(sum(llm_times) / max(1, len(llm_times)), 4)}
            if llm_metrics is not None
            else None
        ),
    }

    out_json = PROJECT_ROOT / "experiments" / "baseline_full_test_mcocr.json"
    out_md = PROJECT_ROOT / "experiments" / "baseline_full_test_mcocr.md"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Báo Cáo Baseline Thực Tế Trên Toàn Bộ Tập Test Sạch MC-OCR 2021",
        "",
        f"- **Số mẫu Test sạch đánh giá**: `{len(gts)}` hóa đơn thật (`splits_70_10_20.json`, đã loại 19 mẫu rỗng).",
        f"- **OCR Engine**: `{args.ocr_engine}` + Tiền xử lý EXIF & Auto-Orient 90°.",
        f"- **Số ảnh được tự động xoay 90°**: `{auto_rotated_count}` | **Số ảnh OCR rỗng**: `{ocr_empty_count}` | **Độ trễ OCR TB**: `{summary['avg_ocr_sec']}s/ảnh`.",
        "",
        "## Bảng Đối Chiếu 4 Trường Chuẩn MC-OCR",
        "",
        "| Cấu hình | Micro-F1 | `total_cost` F1 (Support) | `seller_name` F1 (Support) | `seller_address` F1 (Support) | `timestamp` F1 (Support) | Độ trễ KIE TB |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def _row(label: str, m: Dict[str, Any]) -> str:
        pf = m["per_field"]
        return (
            f"| **{label}** | `{m['micro_f1']*100:.2f}%` | "
            f"`{pf['total_cost']['f1']*100:.2f}%` ({pf['total_cost']['support']}) | "
            f"`{pf['seller_name']['f1']*100:.2f}%` ({pf['seller_name']['support']}) | "
            f"`{pf['seller_address']['f1']*100:.2f}%` ({pf['seller_address']['support']}) | "
            f"`{pf['timestamp']['f1']*100:.2f}%` ({pf['timestamp']['support']}) | "
            f"`{m['avg_sec']}s` |"
        )

    md.append(_row("RegexBaselineExtractor", summary["regex_baseline"]))
    if summary["llm_zero_shot"] is not None:
        md.append(_row(f"LLM Zero-shot ({args.ollama_model})", summary["llm_zero_shot"]))

    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DONE] Đã lưu báo cáo thật tại: {out_md}")


if __name__ == "__main__":
    main()
