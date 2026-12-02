import argparse
import sys
from pathlib import Path
from time import perf_counter

from .inference import INFERENCE_MODES, TARGET_AGES, PortraitError, PortraitGenerator, open_portrait


def main() -> int:
    parser = argparse.ArgumentParser(description="从单人人像生成六个目标年龄。")
    parser.add_argument("image", type=Path, help="本地 JPG 或 PNG 路径")
    parser.add_argument("--output-dir", type=Path, required=True, help="生成 PNG 的本地目录")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--mode", choices=INFERENCE_MODES, help="选择原版、复用编码或小批量推理")
    parser.add_argument("--batch-size", type=int, choices=range(1, len(TARGET_AGES) + 1), help="batched 模式一次处理的年龄数")
    parser.add_argument("--debug", action="store_true", help="在本地显示完整异常链")
    args = parser.parse_args()

    try:
        generator = PortraitGenerator(device=args.device, mode=args.mode, batch_size=args.batch_size)
    except ValueError as exc:
        parser.error(str(exc))

    started = perf_counter()
    try:
        with open_portrait(args.image) as image:
            results = generator.generate_ages(image)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for age, image in results.items():
            image.save(args.output_dir / f"{age}.png")
    except PortraitError as exc:
        if args.debug:
            raise
        print(f"{exc.code}: {exc.message}", file=sys.stderr)
        return 1
    except OSError as exc:
        if args.debug:
            raise
        print(f"无法保存结果 · {exc}", file=sys.stderr)
        return 1

    print(f"已生成 {len(results)} 张图片，用时 {perf_counter() - started:.2f} 秒。{args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
