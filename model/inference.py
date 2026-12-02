import os
from argparse import Namespace
from collections.abc import Iterable
from contextlib import nullcontext
from pathlib import Path
from threading import Lock
from time import perf_counter

from PIL import Image, ImageOps

from .profiling import StageTimings


TARGET_AGES = (15, 25, 35, 45, 55, 65)
INFERENCE_MODES = ("baseline", "cached", "batched")
DEFAULT_INFERENCE_MODE = "cached"
DEFAULT_BATCH_SIZE = 2
WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
SAM_CHECKPOINT = "sam_ffhq_aging.pt"
LANDMARK_MODEL = "shape_predictor_68_face_landmarks.dat"
ERROR_MESSAGES = {
    "INVALID_IMAGE": "无法读取图片，请上传有效的 JPG 或 PNG。",
    "INVALID_AGES": "目标年龄必须从 15、25、35、45、55、65 中选择，且不能重复。",
    "NO_FACE": "未检测到人脸，请换一张清晰的单人人像。",
    "MULTIPLE_FACES": "检测到多张人脸，请上传仅含一张脸的照片。",
    "MODEL_UNAVAILABLE": "年龄变换模型尚未就绪，请检查模型环境和权重。",
    "INFERENCE_FAILED": "年龄变换失败，请重试或更换照片。",
}


class PortraitError(RuntimeError):
    """Stable error code and display message for the API layer."""

    def __init__(self, code: str):
        self.code = code
        self.message = ERROR_MESSAGES[code]
        super().__init__(self.message)


def open_portrait(path: Path) -> Image.Image:
    """Decode a JPG or PNG from disk for the CLI and the evaluator."""
    try:
        with Image.open(path) as image:
            if image.format not in {"JPEG", "PNG"} or getattr(image, "n_frames", 1) != 1:
                raise PortraitError("INVALID_IMAGE")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise PortraitError("INVALID_IMAGE") from exc


def _validate_ages(ages: Iterable[int]) -> tuple[int, ...]:
    try:
        targets = tuple(ages)
    except TypeError as exc:
        raise PortraitError("INVALID_AGES") from exc
    if (
        not targets
        or any(type(age) is not int or age not in TARGET_AGES for age in targets)
        or len(set(targets)) != len(targets)
    ):
        raise PortraitError("INVALID_AGES")
    return targets


class PortraitGenerator:
    """Load SAM once and serialize requests that share the same model."""

    def __init__(
        self,
        weights_dir: Path | None = None,
        device: str | None = None,
        *,
        mode: str | None = None,
        batch_size: int | None = None,
    ):
        self._weights_dir = weights_dir
        self._requested_device = device
        self.mode = mode if mode is not None else os.environ.get("AGE_PORTRAIT_MODE", DEFAULT_INFERENCE_MODE)
        if self.mode not in INFERENCE_MODES:
            raise ValueError(f"mode must be one of {', '.join(INFERENCE_MODES)}")
        if batch_size is None:
            try:
                batch_size = int(os.environ.get("AGE_PORTRAIT_BATCH_SIZE", DEFAULT_BATCH_SIZE))
            except ValueError as exc:
                raise ValueError("AGE_PORTRAIT_BATCH_SIZE must be an integer from 1 to 6") from exc
        if type(batch_size) is not int or not 1 <= batch_size <= len(TARGET_AGES):
            raise ValueError("batch_size must be an integer from 1 to 6")
        self.batch_size = batch_size
        self._lock = Lock()
        self._face_tools = None
        self._sam = None

    @property
    def weights_dir(self) -> Path:
        return Path(self._weights_dir or os.environ.get("AGE_PORTRAIT_WEIGHTS", WEIGHTS_DIR))

    def _load_face_tools(self):
        if self._face_tools is None:
            try:
                import dlib
                from ._sam_source.scripts.align_all_parallel import align_landmarks

                predictor = dlib.shape_predictor(str(self.weights_dir / LANDMARK_MODEL))
                self._face_tools = dlib.get_frontal_face_detector(), predictor, align_landmarks
            except Exception as exc:
                raise PortraitError("MODEL_UNAVAILABLE") from exc
        return self._face_tools

    def _load_sam(self):
        if self._sam is None:
            try:
                import torch
                from ._sam_source.datasets.augmentations import AgeTransformer
                from ._sam_source.models.psp import pSp

                requested = self._requested_device or os.environ.get("AGE_PORTRAIT_DEVICE", "auto")
                device = torch.device(
                    ("cuda" if torch.cuda.is_available() else "cpu")
                    if requested == "auto" else requested
                )
                if device.type not in {"cuda", "cpu"}:
                    raise ValueError(f"SAM supports CUDA or CPU, got {device}")
                path = self.weights_dir / SAM_CHECKPOINT
                checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                opts = Namespace(**(checkpoint["opts"] | {"checkpoint_path": str(path), "device": device}))

                # The released checkpoint provides every inference parameter and buffer.
                # A meta model avoids allocating and initializing a second copy on the CPU.
                with torch.device("meta"):
                    net = pSp(opts, checkpoint=checkpoint)
                net.eval().to(device)
                self._sam = torch, device, net, AgeTransformer
            except Exception as exc:
                raise PortraitError("MODEL_UNAVAILABLE") from exc
        return self._sam

    def load(self) -> str:
        """Preload the weights for service startup and return the selected device."""
        with self._lock:
            self._load_face_tools()
            return str(self._load_sam()[1])

    def _align(self, image: Image.Image) -> Image.Image:
        import numpy as np

        detector, predictor, align_landmarks = self._load_face_tools()
        try:
            rgb = np.asarray(image)
            faces = detector(rgb, 1)
            if len(faces) == 0:
                raise PortraitError("NO_FACE")
            if len(faces) > 1:
                raise PortraitError("MULTIPLE_FACES")
            landmarks = np.array([(part.x, part.y) for part in predictor(rgb, faces[0]).parts()])
            return align_landmarks(image, landmarks)
        except PortraitError:
            raise
        except Exception as exc:
            raise PortraitError("INFERENCE_FAILED") from exc

    def _infer_groups(self, source, targets, torch, device, net, age_transform):
        if self.mode == "baseline":
            for age in targets:
                inputs = age_transform(age)(source).unsqueeze(0).to(device)
                yield (age,), net(inputs, resize=False, randomize_noise=False)
            return

        # Match SAM's latent composition. Only the pretrained RGB encoder is age-independent.
        base = None
        if net.opts.start_from_latent_avg:
            base = net.latent_avg
        elif net.opts.start_from_encoded_w_plus:
            rgb = source.unsqueeze(0).contiguous().to(device)
            base = net.pretrained_encoder(rgb) + net.latent_avg

        size = self.batch_size if self.mode == "batched" else 1
        for offset in range(0, len(targets), size):
            group = targets[offset:offset + size]
            inputs = torch.stack([age_transform(age)(source) for age in group]).to(device)
            codes = net.encoder(inputs)
            if base is not None:
                codes = codes + base
            yield group, net(codes, input_code=True, input_is_full=True, resize=False, randomize_noise=False)

    def generate_ages(
        self,
        image: Image.Image,
        ages: Iterable[int] = TARGET_AGES,
        *,
        timings: dict[str, float] | None = None,
    ) -> dict[int, Image.Image]:
        targets = _validate_ages(ages)
        if not isinstance(image, Image.Image):
            raise PortraitError("INVALID_IMAGE")
        try:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, ValueError, SyntaxError) as exc:
            raise PortraitError("INVALID_IMAGE") from exc

        with self._lock:
            alignment_started = perf_counter() if timings is not None else 0.0
            try:
                aligned = self._align(rgb)
            finally:
                rgb.close()
            alignment_seconds = perf_counter() - alignment_started if timings is not None else 0.0
            try:
                import numpy as np

                torch, device, net, age_transform = self._load_sam()
                measured = StageTimings(torch, device) if timings is not None else None
                network = measured.network(net) if measured else nullcontext()
                # SAM receives RGB in [-1, 1] plus its official target-age channel.
                source = torch.from_numpy(np.array(aligned)).permute(2, 0, 1).float().div_(127.5).sub_(1)
                results = {}
                with network, torch.inference_mode():
                    for group, output in self._infer_groups(source, targets, torch, device, net, age_transform):
                        with (measured.measure("rendering") if measured else nullcontext()):
                            pixels = output.permute(0, 2, 3, 1).add(1).div(2).clamp(0, 1).mul(255)
                            arrays = pixels.to(dtype=torch.uint8, device="cpu").numpy()
                            results.update((age, Image.fromarray(array)) for age, array in zip(group, arrays, strict=True))
                if measured:
                    timings.update(alignment_seconds=alignment_seconds, **measured.seconds())
                return results
            except PortraitError:
                raise
            except Exception as exc:
                raise PortraitError("INFERENCE_FAILED") from exc
            finally:
                aligned.close()


_generator_init_lock = Lock()
_generator = None


def generate_ages(image: Image.Image, ages: Iterable[int] = TARGET_AGES) -> dict[int, Image.Image]:
    """Generate ordered, age-keyed 1024 × 1024 PIL RGB images from one portrait."""
    global _generator

    with _generator_init_lock:
        if _generator is None:
            _generator = PortraitGenerator()
    return _generator.generate_ages(image, ages)
