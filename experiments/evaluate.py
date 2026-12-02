"""Run a local six-age batch and write anonymous, per-sample and aggregate metrics."""

import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from model import TARGET_AGES, PortraitError, PortraitGenerator
from model.inference import WEIGHTS_DIR, open_portrait


def evaluate_case(generator, image, *, metrics=None, reference_image=None):
    started = perf_counter()
    try:
        results = generator.generate_ages(image)
    except PortraitError as exc:
        return {"status": exc.code}
    duration = perf_counter() - started
    if list(results) != list(TARGET_AGES) or any(
        result.size != (1024, 1024) or result.mode != "RGB" for result in results.values()
    ):
        return {"status": "INVALID_OUTPUT"}

    case = {"status": "ok", "generate_seconds": duration}
    if metrics is not None:
        reference = image if reference_image is None else reference_image
        case["source_face_found"], case["measurements"] = metrics.measure(reference, results)
    return case


def summarize(cases):
    successes = [case for case in cases if case["status"] == "ok"]
    durations = [case["generate_seconds"] for case in successes]
    stats = {
        "total": len(cases),
        "successful": len(successes),
        "success_rate": len(successes) / len(cases),
        "failures": {},
        "warm_seconds": None,
    }
    for case in cases:
        if case["status"] != "ok":
            code = case["status"]
            stats["failures"][code] = stats["failures"].get(code, 0) + 1
    if durations:
        stats["warm_seconds"] = {"median": median(durations), "min": min(durations), "max": max(durations)}

    measured = [case for case in successes if "measurements" in case]
    if not measured:
        return stats

    age_pairs = []
    per_age = {}
    for age in TARGET_AGES:
        readings = [case["measurements"][str(age)] for case in measured]
        ages = [row["estimated_age"] for row in readings if row["estimated_age"] is not None]
        similarities = [row["cosine"] for row in readings if row["cosine"] is not None]
        per_age[str(age)] = {
            "age_mae": mean(abs(estimate - age) for estimate in ages) if ages else None,
            "age_missing": len(readings) - len(ages),
            "identity_mean": mean(similarities) if similarities else None,
            "identity_min": min(similarities) if similarities else None,
            "identity_max": max(similarities) if similarities else None,
            "identity_missing": len(readings) - len(similarities),
        }
    for case in measured:
        estimates = [case["measurements"][str(age)]["estimated_age"] for age in TARGET_AGES]
        age_pairs.extend(left < right for left, right in zip(estimates, estimates[1:])
                         if left is not None and right is not None)
    stats["metrics"] = {
        "cases": len(measured),
        "source_face_missing": sum(not case["source_face_found"] for case in measured),
        "adjacent_increasing": sum(age_pairs),
        "adjacent_measured": len(age_pairs),
        "adjacent_expected": len(measured) * (len(TARGET_AGES) - 1),
        "adjacent_increasing_rate": mean(age_pairs) if age_pairs else None,
        "per_age": per_age,
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="folder of JPG and PNG samples with permission to process")
    parser.add_argument("--output", type=Path, required=True)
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

    import torch

    metrics = None
    if args.quality_metrics:
        from .quality import QualityMetrics

        metrics = QualityMetrics(args.metrics_dir)
    generator = PortraitGenerator(device=args.device)
    start = perf_counter()
    device = generator.load()
    load_seconds = perf_counter() - start
    gpu = torch.device(device) if device.startswith("cuda") else None

    # Warm up with the first suitable sample. It is still measured in the batch below.
    for path in paths:
        try:
            generator.generate_ages(open_portrait(path))
        except PortraitError:
            continue
        break
    if gpu is not None:
        torch.cuda.reset_peak_memory_stats(gpu)

    cases = []
    for index, path in enumerate(paths, 1):
        try:
            image = open_portrait(path)
        except PortraitError as exc:
            case = {"status": exc.code}
        else:
            case = evaluate_case(generator, image, metrics=metrics)
        cases.append({"sample": index, **case})
        print(f"{index}/{len(paths)} {case['status']}", flush=True)

    output = {
        "model_load_seconds": load_seconds,
        "device": device,
        "gpu": torch.cuda.get_device_name(gpu) if gpu is not None else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda if gpu is not None else None,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(gpu) / 2**20 if gpu is not None else None,
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved(gpu) / 2**20 if gpu is not None else None,
        "summary": summarize(cases),
        "samples": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
