from collections.abc import AsyncGenerator
from io import BytesIO

from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect, Request

from model import PortraitError

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_FORM_BYTES = MAX_UPLOAD_BYTES + 64 * 1024
MAX_IMAGE_PIXELS = 24_000_000
MAX_WORKING_EDGE = 2048


class UploadTooLarge(MultiPartException):
    pass


class PortraitMultipartParser(MultiPartParser):
    # Keep bounded uploads in memory and close the buffer as soon as decoding finishes.
    spool_max_size = MAX_FORM_BYTES


async def limited_stream(request: Request) -> AsyncGenerator[bytes, None]:
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_FORM_BYTES:
            raise UploadTooLarge("Multipart body exceeds the size limit.")
        yield chunk


def decode_portrait(contents: bytes) -> Image.Image:
    """Verify the original bytes, then decode one orientation-corrected RGB image."""
    try:
        with Image.open(BytesIO(contents), formats=("JPEG", "PNG")) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS or getattr(source, "n_frames", 1) != 1:
                raise PortraitError("INVALID_IMAGE")
            source.verify()
        with Image.open(BytesIO(contents), formats=("JPEG", "PNG")) as source:
            image = ImageOps.exif_transpose(source)
            image.thumbnail((MAX_WORKING_EDGE, MAX_WORKING_EDGE), Image.Resampling.LANCZOS)
            rgb = image.convert("RGB")
            rgb.info.clear()
            return rgb
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise PortraitError("INVALID_IMAGE") from exc


async def read_portrait(request: Request) -> Image.Image:
    media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type != "multipart/form-data":
        raise PortraitError("INVALID_IMAGE")

    try:
        content_length = request.headers.get("content-length")
        if content_length is not None and int(content_length) > MAX_FORM_BYTES:
            raise UploadTooLarge("Multipart body exceeds the size limit.")
        form = await PortraitMultipartParser(
            request.headers, limited_stream(request), max_files=1, max_fields=0,
        ).parse()
    except UploadTooLarge:
        raise
    except (MultiPartException, ValueError, ClientDisconnect) as exc:
        raise PortraitError("INVALID_IMAGE") from exc

    try:
        upload = form.get("image")
        if not isinstance(upload, UploadFile):
            raise PortraitError("INVALID_IMAGE")
        if upload.size is not None and upload.size > MAX_UPLOAD_BYTES:
            raise UploadTooLarge("Image exceeds the size limit.")
        contents = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise UploadTooLarge("Image exceeds the size limit.")
        return await run_in_threadpool(decode_portrait, contents)
    finally:
        await form.close()
