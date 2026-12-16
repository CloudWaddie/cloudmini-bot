"""Image download and normalization for Gemma 4 / CloudMini vision inputs."""

from __future__ import annotations

import base64
import io
import logging
from dataclasses import dataclass

import httpx
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
ALLOWED_IMAGE_CONTENT_TYPES = (
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/gif",
    "image/bmp",
)


@dataclass(frozen=True)
class PreparedImage:
    data_url: str
    mime_type: str
    width: int
    height: int
    byte_size: int
    source_name: str


def is_image_attachment(content_type: str | None, filename: str | None) -> bool:
    if content_type:
        base_ct = content_type.split(";", 1)[0].strip().lower()
        if base_ct in ALLOWED_IMAGE_CONTENT_TYPES:
            return True
    if filename:
        low = filename.lower().split("?", 1)[0]
        return low.endswith(IMAGE_EXTENSIONS)
    return False


def encode_image_bytes(
    raw: bytes,
    *,
    max_edge: int = 1024,
    max_bytes: int = 2 * 1024 * 1024,
    source_name: str = "image",
) -> PreparedImage:
    """Decode, orient, downscale, and compress an image into a data URL."""
    with Image.open(io.BytesIO(raw)) as img:
        # Handle animated GIF/WebP by grabbing the first frame.
        if getattr(img, "is_animated", False):
            img.seek(0)
        img = ImageOps.exif_transpose(img)
        has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)

        if max(img.size) > max_edge:
            img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)

        # Preserve sharp text/UI screenshots as PNG when small; otherwise JPEG.
        if has_alpha:
            bg = Image.new("RGB", img.size, (24, 25, 28))
            rgba = img.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[-1])
            rgb = bg
        else:
            rgb = img.convert("RGB")

        out = io.BytesIO()
        rgb.save(out, format="PNG", optimize=True)
        mime = "image/png"
        encoded = out.getvalue()

        if len(encoded) > max_bytes or (len(encoded) > 350_000 and max(rgb.size) >= 600):
            for quality in (88, 78, 66, 54):
                out = io.BytesIO()
                rgb.save(out, format="JPEG", quality=quality, optimize=True)
                encoded = out.getvalue()
                mime = "image/jpeg"
                if len(encoded) <= max_bytes:
                    break

        if len(encoded) > max_bytes:
            # Final aggressive downscale to guarantee byte cap.
            scale = (max_bytes / len(encoded)) ** 0.5 * 0.9
            nw = max(128, int(rgb.width * scale))
            nh = max(128, int(rgb.height * scale))
            rgb = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            rgb.save(out, format="JPEG", quality=70, optimize=True)
            encoded = out.getvalue()
            mime = "image/jpeg"

        b64 = base64.b64encode(encoded).decode("ascii")
        return PreparedImage(
            data_url=f"data:{mime};base64,{b64}",
            mime_type=mime,
            width=rgb.width,
            height=rgb.height,
            byte_size=len(encoded),
            source_name=source_name,
        )


async def fetch_and_prepare_image(
    client: httpx.AsyncClient,
    url: str,
    *,
    max_edge: int = 1024,
    max_bytes: int = 2 * 1024 * 1024,
    download_limit_bytes: int = 12 * 1024 * 1024,
    source_name: str = "image",
) -> PreparedImage | None:
    """Download an image URL safely with strict size bounds and encode for vLLM."""
    try:
        async with client.stream("GET", url, timeout=20.0, follow_redirects=True) as resp:
            resp.raise_for_status()
            buf = bytearray()
            async for chunk in resp.aiter_bytes(65536):
                buf.extend(chunk)
                if len(buf) > download_limit_bytes:
                    logger.warning("Skipping oversized image %s (> %d bytes)", source_name, download_limit_bytes)
                    return None
        return encode_image_bytes(
            bytes(buf),
            max_edge=max_edge,
            max_bytes=max_bytes,
            source_name=source_name,
        )
    except Exception as exc:
        logger.warning("Failed to prepare image %s: %s", source_name, exc)
        return None
