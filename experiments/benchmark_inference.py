"""Compare sequential, cached and microbatched six-age inference on the same portraits."""

import argparse
import gc
import json
import math
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from model import INFERENCE_MODES, TARGET_AGES, PortraitError, PortraitGenerator
from model.inference import open_portrait


def summarize_times(samples: list[float]) -> dict | None:
    if not samples:
        return None
    ordered = sorted(samples)
    return {
        "median_seconds": round(median(ordered), 6),
        "p95_seconds": round(ordered[math.ceil(0.95 * len(ordered)) - 1], 6),
        "min_seconds": round(ordered[0], 6),
        "max_seconds": round(ordered[-1], 6),
    }


def compare_pixels(reference: np.ndarray, actual: np.ndarray) -> dict:
    difference = np.abs(np.subtract(reference, actual, dtype=np.int16))
    return {
        "values": difference.size,
        "changed": int(np.count_nonzero(difference)),
        "absolute_difference": int(difference.sum()),
        "largest_difference": int(difference.max()),
    }


def summarize_difference(differences: list[dict]) -> dict | None:
    if not differences:
        return None
    values = sum(item["values"] for item in differences)
    return {
        "compared_images": len(differences),
        "pixel_mae_0_255": sum(item["absolute_difference"] for item in differences) / values,
        "changed_fraction": sum(item["changed"] for item in differences) / values,
        "max_absolute_difference_0_255": max(item["largest_difference"] for item in differences),
    }


def measure(generator: PortraitGenerator, image: Image.Image, device: torch.device) -> tuple[dict[int, Image.Image], float]:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = perf_counter()
    results = generator.generate_ages(image)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return results, perf_counter() - started


def warm_up(generator: PortraitGenerator, paths: list[Path], warmups: int) -> None:
    if not warmups:
        return
    for path in paths:
        try:
            with open_portrait(path) as image:
                for _ in range(warmups):
                    for generated in generator.generate_ages(image).values():
                        generated.close()
            return
        except PortraitError as error:
            if error.code not in {"NO_FACE", "MULTIPLE_FACES", "INVALID_IMAGE"}:
                raise
    raise ValueError("No usable portrait found for warm-up")


def profile_stages(generator: PortraitGenerator, paths: list[Path], count: int) -> dict | None:
    if not count:
        return None
    captures = []
    for path in paths:
        timings = {}
        try:
            with open_portrait(path) as image:
                for generated in generator.generate_ages(image, timings=timings).values():
                    generated.close()
        except PortraitError as error:
            if error.code not in {"NO_FACE", "MULTIPLE_FACES", "INVALID_IMAGE"}:
                raise
            continue
        captures.append(timings)
        if len(captures) == count:
            break
    return {
        "requests": len(captures),
        "median_seconds": {stage: round(median(timings[stage] for timings in captures), 6) for stage in captures[0]} if captures else {},
    }


def benchmark_mode(args, paths, mode, baseline):
    generator = PortraitGenerator(device=args.device, mode=mode, batch_size=args.batch_size if mode == "batched" else None)
    started = perf_counter()
    device = torch.device(generator.load())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    load_seconds = perf_counter() - started
    warm_up(generator, paths, args.warmups)

    samples = []
    differences: dict[int, list[dict]] = {age: [] for age in TARGET_AGES}
    for index, path in enumerate(paths, 1):
        for repeat in range(1, args.repeats + 1):
            sample = {"case": index, "repeat": repeat}
            try:
                with open_portrait(path) as image:
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    results, latency = measure(generator, image, device)
                try:
                    if tuple(results) != TARGET_AGES or any(image.size != (1024, 1024) or image.mode != "RGB" for image in results.values()):
                        raise RuntimeError(f"Unexpected output contract in {mode} case {index}")
                    sample["seconds"] = round(latency, 6)
                    if device.type == "cuda":
                        sample["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 3)
                        sample["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved(device) / 2**20, 3)
                    if repeat == 1:
                        if mode == "baseline":
                            baseline[index] = {age: np.array(image) for age, image in results.items()}
                        elif index in baseline:
                            for age, image in results.items():
                                differences[age].append(compare_pixels(baseline[index][age], np.asarray(image)))
                finally:
                    for generated in results.values():
                        generated.close()
            except PortraitError as error:
                sample["error"] = error.code
            samples.append(sample)
        print(f"{mode}: {index}/{len(paths)}", flush=True)

    successful = [sample for sample in samples if "seconds" in sample]
    report = {
        "mode": mode,
        "batch_size": args.batch_size if mode == "batched" else 1,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "model_load_seconds": round(load_seconds, 6),
        "successful": len(successful),
        "latency": summarize_times([sample["seconds"] for sample in successful]),
        "peak_allocated_mib": max((sample["peak_allocated_mib"] for sample in successful), default=None) if device.type == "cuda" else None,
        "peak_reserved_mib": max((sample["peak_reserved_mib"] for sample in successful), default=None) if device.type == "cuda" else None,
        "stages": profile_stages(generator, paths, args.profile_requests),
        "samples": samples,
    }
    if mode != "baseline":
        report["difference_vs_baseline"] = {
            "overall": summarize_difference([item for group in differences.values() for item in group]),
            "by_age": {str(age): summarize_difference(group) for age, group in differences.items()},
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_path", type=Path, help="JPG/PNG portrait or directory of portraits")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-images", type=int, default=20, help="maximum paired inputs kept in memory")
    parser.add_argument("--profile-requests", type=int, default=3, help="extra instrumented requests per mode")
    args = parser.parse_args()
    if not 2 <= args.batch_size <= len(TARGET_AGES) or min(args.warmups, args.profile_requests) < 0 or min(args.repeats, args.max_images) < 1:
        parser.error("batch size must be 2–6, warmups/profile-requests nonnegative, and repeats/max-images positive")

    candidates = sorted(args.image_path.iterdir()) if args.image_path.is_dir() else [args.image_path]
    paths = [path for path in candidates if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}][:args.max_images]
    if not paths:
        parser.error("no JPG/PNG images found")

    baseline = {}
    runs = []
    for mode in ("baseline", "cached", "batched"):
        assert mode in INFERENCE_MODES
        gc.collect()
        if args.device != "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        runs.append(benchmark_mode(args, paths, mode, baseline))

    output = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "protocol": {
            "portraits": len(paths),
            "target_ages": TARGET_AGES,
            "warmup_requests_each_mode": args.warmups,
            "repeats_per_portrait": args.repeats,
            "extra_profile_requests_each_mode": args.profile_requests,
            "latency": "generate_ages only, including alignment and host conversion; CUDA synchronized",
            "difference": "first repetition per portrait, compared to the matching baseline RGB channel values",
            "percentiles": "p95 nearest rank",
        },
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
