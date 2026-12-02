"""Evaluate the same local portraits at original and reduced brightness."""

import argparse
import json
from pathlib import Path
from statistics import mean

from PIL import ImageEnhance

from model import PortraitError, PortraitGenerator
from model.inference import WEIGHTS_DIR, open_portrait

from .evaluate import evaluate_case, summarize


def compare_measurements(original, adjusted):
    baseline = {case["sample"]: case["measurements"] for case in original if "measurements" in case}
    age_pairs = []
    identity_pairs = []
    for case in adjusted:
        reference = baseline.get(case["sample"])
        if reference is None or "measurements" not in case:
            continue
        for age, after in case["measurements"].items():
            before = reference[age]
            if before["estimated_age"] is not None and after["estimated_age"] is not None:
                age_pairs.append((int(age), before["estimated_age"], after["estimated_age"]))
            if before["cosine"] is not None and after["cosine"] is not None:
                identity_pairs.append((before["cosine"], after["cosine"]))

    return {
        "age_pairs": len(age_pairs),
        "baseline_age_mae": mean(abs(age - before) for age, before, _ in age_pairs) if age_pairs else None,
        "adjusted_age_mae": mean(abs(age - after) for age, _, after in age_pairs) if age_pairs else None,
        "mean_apparent_age_abs_change": mean(abs(after - before) for _, before, after in age_pairs)
        if age_pairs else None,
        "identity_pairs": len(identity_pairs),
        "baseline_identity_mean": mean(before for before, _ in identity_pairs) if identity_pairs else None,
        "adjusted_identity_mean": mean(after for _, after in identity_pairs) if identity_pairs else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="directory of authorized JPG and PNG samples")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--brightness", type=float, nargs="+", default=[0.35, 0.12])
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--quality-metrics", action="store_true")
    parser.add_argument("--metrics-dir", type=Path, default=WEIGHTS_DIR)
    args = parser.parse_args()

    if not args.images.is_dir():
        parser.error("images must be a local directory")
    paths = sorted(path for path in args.images.iterdir() if path.is_file()
                   and path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        parser.error("no JPG or PNG samples found")
    if any(not 0 < value < 1 for value in args.brightness):
        parser.error("brightness factors must be between 0 and 1")
    if len(set(args.brightness)) != len(args.brightness):
        parser.error("brightness factors must be distinct")

    metrics = None
    if args.quality_metrics:
        from .quality import QualityMetrics

        metrics = QualityMetrics(args.metrics_dir)

    generator = PortraitGenerator(device=args.device)
    device = generator.load()
    conditions = [1.0, *args.brightness]
    cases = {str(factor): [] for factor in conditions}
    warmed_up = False
    for index, path in enumerate(paths, 1):
        try:
            image = open_portrait(path)
        except PortraitError as exc:
            for rows in cases.values():
                rows.append({"sample": index, "status": exc.code})
            print(f"{index}/{len(paths)} {exc.code}", flush=True)
            continue

        if not warmed_up:
            warmed_up = evaluate_case(generator, image)["status"] == "ok"
        statuses = []
        for factor in conditions:
            adjusted = image if factor == 1 else ImageEnhance.Brightness(image).enhance(factor)
            case = evaluate_case(generator, adjusted, metrics=metrics, reference_image=image)
            cases[str(factor)].append({"sample": index, **case})
            statuses.append(f"{factor:g}={case['status']}")
        print(f"{index}/{len(paths)} {' '.join(statuses)}", flush=True)

    successful_ids = [set(row["sample"] for row in rows if row["status"] == "ok")
                      for rows in cases.values()]
    common_ids = sorted(set.intersection(*successful_ids))
    common_id_set = set(common_ids)
    report = {
        "device": device,
        "brightness_factors": conditions,
        "summaries": {level: summarize(rows) for level, rows in cases.items()},
        "successful_in_every_condition": common_ids,
        "matched_success_summaries": {
            level: summarize([row for row in rows if row["sample"] in common_id_set])
            for level, rows in cases.items()
        } if common_ids else None,
        "samples": cases,
    }
    if metrics is not None:
        report["baseline_comparisons"] = {
            level: compare_measurements(cases["1.0"], cases[level]) for level in cases if level != "1.0"
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
