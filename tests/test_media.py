from __future__ import annotations

import io
from PIL import Image

from cloudmini_bot.media import encode_image_bytes, is_image_attachment


def test_is_image_attachment() -> None:
    assert is_image_attachment("image/png; charset=binary", "foo.bin")
    assert is_image_attachment(None, "screenshot.WEBP")
    assert not is_image_attachment("application/pdf", "doc.pdf")


def test_encode_image_downscales_and_handles_gif() -> None:
    # Oversized RGBA image gets resized to <= 512 and composited cleanly.
    big = Image.new("RGBA", (1800, 900), (255, 0, 0, 128))
    buf = io.BytesIO()
    big.save(buf, format="PNG")
    prepared = encode_image_bytes(buf.getvalue(), max_edge=512, max_bytes=200_000, source_name="big.png")
    assert prepared.width == 512
    assert prepared.height == 256
    assert prepared.byte_size <= 200_000
    assert prepared.data_url.startswith("data:image/")

    # Animated GIF takes first frame without error.
    f1 = Image.new("RGB", (64, 64), (10, 20, 30))
    f2 = Image.new("RGB", (64, 64), (200, 100, 50))
    gbuf = io.BytesIO()
    f1.save(gbuf, format="GIF", save_all=True, append_images=[f2], duration=100, loop=0)
    gif_prepared = encode_image_bytes(gbuf.getvalue(), max_edge=256, source_name="anim.gif")
    assert gif_prepared.width == 64
    assert gif_prepared.height == 64
