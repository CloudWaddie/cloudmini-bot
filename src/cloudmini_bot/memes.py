"""Keyless meme GIF template discovery, local library, and Pillow text overlay rendering."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import math
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw, ImageFont

from .config import BotConfig
from .llm import CloudMiniClient
from .media import encode_image_bytes

logger = logging.getLogger(__name__)

IMGFLIP_MEMES_URL = "https://api.imgflip.com/get_memes?type=gif"
REDDIT_HOT_URL = "https://www.reddit.com/r/{subreddit}/hot.json?limit=25&raw_json=1"
MEME_API_URL = "https://meme-api.com/gimme/{subreddit}/{count}"

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/anton/Anton-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
)

_TAG_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "your", "you", "are", "was",
        "when", "what", "meme", "memes", "gif", "gifs", "template", "his", "her", "its",
        "into", "out", "not", "but", "all", "can", "has", "have", "just", "like", "about",
        "how", "why", "who", "will", "one", "two", "get", "got", "they", "them", "then",
        "there", "their", "been", "were", "would", "could", "should", "does", "did", "doing",
    }
)

_DISCORD_TAG_RE = re.compile(r"<[@#!&:][^>]*>")
_MENTION_RE = re.compile(r"@(?:everyone|here)\b", re.IGNORECASE)
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_SPACE_RE = re.compile(r"\s+")
_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_-]+")


@dataclass
class TextSlot:
    name: str
    x: float
    y: float
    w: float
    h: float
    align: str = "center"
    uppercase: bool = True
    max_chars: int = 80
    font_scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "align": self.align,
            "uppercase": self.uppercase,
            "max_chars": self.max_chars,
            "font_scale": self.font_scale,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TextSlot":
        return cls(
            name=str(data.get("name") or "text"),
            x=float(data.get("x", 0.04)),
            y=float(data.get("y", 0.69)),
            w=float(data.get("w", 0.92)),
            h=float(data.get("h", 0.28)),
            align=str(data.get("align") or "center"),
            uppercase=bool(data.get("uppercase", True)),
            max_chars=int(data.get("max_chars", 80)),
            font_scale=float(data.get("font_scale", 1.0)),
        )


def default_slots(box_count: int = 2) -> list[TextSlot]:
    if box_count <= 1:
        return [TextSlot("bottom", 0.04, 0.68, 0.92, 0.28)]
    if box_count == 2:
        return [
            TextSlot("top", 0.04, 0.03, 0.92, 0.28),
            TextSlot("bottom", 0.04, 0.69, 0.92, 0.28),
        ]
    return [
        TextSlot("top", 0.04, 0.03, 0.92, 0.26),
        TextSlot("middle", 0.04, 0.37, 0.92, 0.26),
        TextSlot("bottom", 0.04, 0.71, 0.92, 0.26),
    ]


@dataclass
class MemeTemplate:
    id: str
    name: str
    description: str
    tags: list[str]
    source: str
    source_id: str
    file: str
    width: int
    height: int
    slots: list[TextSlot] = field(default_factory=list)
    added_at: float = 0.0
    uses: int = 0
    score: int = 0
    phash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "tags": list(self.tags),
            "source": self.source,
            "source_id": self.source_id,
            "file": self.file,
            "width": self.width,
            "height": self.height,
            "slots": [s.to_dict() for s in self.slots],
            "added_at": self.added_at,
            "uses": self.uses,
            "score": self.score,
            "phash": self.phash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemeTemplate":
        slots = [TextSlot.from_dict(s) for s in (data.get("slots") or []) if isinstance(s, dict)]
        return cls(
            id=str(data.get("id") or ""),
            name=str(data.get("name") or ""),
            description=str(data.get("description") or ""),
            tags=[str(t) for t in (data.get("tags") or [])],
            source=str(data.get("source") or ""),
            source_id=str(data.get("source_id") or ""),
            file=str(data.get("file") or ""),
            width=int(data.get("width") or 0),
            height=int(data.get("height") or 0),
            slots=slots or default_slots(2),
            added_at=float(data.get("added_at") or 0.0),
            uses=int(data.get("uses") or 0),
            score=int(data.get("score") or 0),
            phash=str(data.get("phash") or ""),
        )


def sanitize_meme_text(text: str, *, max_chars: int = 80) -> str:
    s = _DISCORD_TAG_RE.sub("", str(text or ""))
    s = _MENTION_RE.sub("", s)
    s = _CONTROL_RE.sub(" ", s)
    s = _SPACE_RE.sub(" ", s).strip()
    if max_chars > 0 and len(s) > max_chars:
        s = s[: max_chars - 1].rstrip() + "…"
    return s


def derive_tags(text: str, *, limit: int = 8) -> list[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    tags: list[str] = []
    for word in words:
        if len(word) < 3 or word in _TAG_STOPWORDS or word in tags:
            continue
        tags.append(word)
        if len(tags) >= limit:
            break
    return tags


def is_gif_attachment(content_type: str | None, filename: str | None) -> bool:
    if content_type:
        base = content_type.split(";", 1)[0].strip().lower()
        if base == "image/gif":
            return True
    if filename:
        return filename.lower().split("?", 1)[0].endswith(".gif")
    return False


def upload_template_id(raw: bytes) -> str:
    return f"upload:{hashlib.sha1(raw).hexdigest()[:12]}"


def safe_filename(name: str, *, fallback: str = "meme") -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", (name or "").lower()).strip("-")
    return (slug or fallback)[:48]


def _safe_id(template_id: str) -> str:
    return _SAFE_ID_RE.sub("_", template_id).strip("_")[:80] or "template"


def perceptual_hash(raw: bytes) -> str:
    with Image.open(io.BytesIO(raw)) as img:
        if getattr(img, "is_animated", False):
            img.seek(0)
        frame = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(frame.get_flattened_data()) if hasattr(frame, "get_flattened_data") else list(frame.getdata())
        bits = 0
        for row in range(8):
            for col in range(8):
                left = pixels[row * 9 + col]
                right = pixels[row * 9 + col + 1]
                bits = (bits << 1) | (1 if left > right else 0)
        return f"{bits:016x}"


def _hash_distance(a: str, b: str) -> int:
    try:
        return bin(int(a, 16) ^ int(b, 16)).count("1")
    except ValueError:
        return 64


def _inspect_gif(raw: bytes) -> tuple[int, int, int] | None:
    try:
        with Image.open(io.BytesIO(raw)) as img:
            width, height = img.size
            frames = getattr(img, "n_frames", 1)
            if width <= 0 or height <= 0 or frames <= 0:
                return None
            return width, height, frames
    except Exception:
        return None


def _read_gif_frames(raw: bytes) -> tuple[list[Image.Image], list[int]] | None:
    try:
        with Image.open(io.BytesIO(raw)) as img:
            n = getattr(img, "n_frames", 1)
            if n <= 0:
                return None
            frames: list[Image.Image] = []
            durations: list[int] = []
            for i in range(n):
                img.seek(i)
                durations.append(int(img.info.get("duration", 100) or 100))
                frames.append(img.convert("RGBA").copy())
            return frames, durations
    except Exception as exc:
        logger.warning("Invalid GIF data: %s", exc)
        return None


def _encode_gif_frames(
    frames: list[Image.Image],
    durations: list[int],
    *,
    max_bytes: int,
) -> bytes | None:
    for scale in (1.0, 0.8, 0.65):
        if scale < 1.0:
            fw, fh = frames[0].size
            nw, nh = max(1, round(fw * scale)), max(1, round(fh * scale))
            use_frames = [f.resize((nw, nh), Image.Resampling.LANCZOS) for f in frames]
        else:
            use_frames = frames
        for step in (1, 2):
            fs = use_frames[::step]
            ds = [d * step for d in durations[::step]]
            buf = io.BytesIO()
            try:
                fs[0].save(
                    buf,
                    format="GIF",
                    save_all=True,
                    append_images=fs[1:],
                    duration=ds if len(ds) > 1 else ds[0],
                    loop=0,
                    disposal=2,
                    optimize=True,
                )
            except Exception as exc:
                logger.warning("GIF encode failed: %s", exc)
                continue
            data = buf.getvalue()
            if len(data) <= max_bytes:
                return data
    return None


def normalize_gif(
    raw: bytes,
    *,
    max_width: int = 420,
    max_duration: float = 6.0,
    max_bytes: int = 1_200_000,
) -> tuple[bytes, int, int] | None:
    parsed = _read_gif_frames(raw)
    if parsed is None:
        return None
    frames, durations = parsed
    total = sum(durations)
    if total > max_duration * 1000:
        step = max(1, math.ceil(total / (max_duration * 1000)))
        frames = frames[::step]
        durations = [d * step for d in durations[::step]]
        acc = 0
        kept_frames: list[Image.Image] = []
        kept_durations: list[int] = []
        for frame, duration in zip(frames, durations):
            if acc >= max_duration * 1000:
                break
            kept_frames.append(frame)
            kept_durations.append(duration)
            acc += duration
        frames, durations = kept_frames, kept_durations
    if not frames:
        return None
    width, height = frames[0].size
    if width > max_width:
        scale = max_width / width
        nw, nh = max_width, max(1, round(height * scale))
        frames = [f.resize((nw, nh), Image.Resampling.LANCZOS) for f in frames]
    data = _encode_gif_frames(frames, durations, max_bytes=max_bytes)
    if data is None:
        return None
    info = _inspect_gif(data)
    if info is None:
        return None
    return data, info[0], info[1]


def convert_video_to_gif(
    raw: bytes,
    *,
    ffmpeg_path: str = "ffmpeg",
    max_width: int = 420,
    fps: int = 10,
    max_duration: float = 6.0,
    colors: int = 64,
) -> bytes | None:
    ffmpeg = shutil.which(ffmpeg_path)
    if ffmpeg is None and Path(ffmpeg_path).is_file():
        ffmpeg = ffmpeg_path
    if ffmpeg is None:
        logger.warning("ffmpeg not found (%r); cannot convert video meme templates", ffmpeg_path)
        return None
    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "in.mp4"
        dst = Path(tmpdir) / "out.gif"
        src.write_bytes(raw)
        vf = (
            f"fps={fps},scale={max_width}:-1:flags=lanczos,"
            f"split[s0][s1];[s0]palettegen=max_colors={colors}:stats_mode=diff[p];"
            f"[s1][p]paletteuse=dither=none"
        )
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-an",
            "-t",
            f"{max_duration:g}",
            "-vf",
            vf,
            "-loop",
            "0",
            str(dst),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=45)
        except Exception as exc:
            logger.warning("ffmpeg conversion failed: %s", exc)
            return None
        if not dst.is_file():
            return None
        return dst.read_bytes()


def resolve_font_path(preferred: str = "") -> str | None:
    if preferred and Path(preferred).is_file():
        return preferred
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


@lru_cache(maxsize=64)
def _load_font(font_path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path:
        try:
            return ImageFont.truetype(font_path, size)
        except Exception:
            pass
    return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: int, stroke: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = ""
    for word in words:
        pieces = [word]
        if draw.textlength(word, font=font) + 2 * stroke > max_width and len(word) > 1:
            pieces = []
            chunk = ""
            for ch in word:
                if chunk and draw.textlength(chunk + ch, font=font) + 2 * stroke > max_width:
                    pieces.append(chunk)
                    chunk = ch
                else:
                    chunk += ch
            if chunk:
                pieces.append(chunk)
        for piece in pieces:
            trial = f"{current} {piece}".strip()
            if current and draw.textlength(trial, font=font) + 2 * stroke > max_width:
                lines.append(current)
                current = piece
            else:
                current = trial
    if current:
        lines.append(current)
    return lines


def _draw_slot_text(
    draw: ImageDraw.ImageDraw,
    slot: TextSlot,
    text: str,
    width: int,
    height: int,
    font_path: str | None,
) -> None:
    box_x = int(slot.x * width)
    box_y = int(slot.y * height)
    box_w = max(1, int(slot.w * width))
    box_h = max(1, int(slot.h * height))
    max_size = max(12, int(box_h * 0.85 * slot.font_scale))
    min_size = 10
    chosen: tuple[Any, list[str], int, int] | None = None
    size = max_size
    while size >= min_size:
        font = _load_font(font_path, size)
        stroke = max(1, round(size * 0.08))
        lines = _wrap_text(draw, text, font, box_w - 2 * stroke, stroke)
        line_h = int(size * 1.08)
        total_h = line_h * len(lines) + 2 * stroke
        max_w = max((draw.textbbox((0, 0), ln, font=font, stroke_width=stroke)[2] for ln in lines), default=0)
        if total_h <= box_h and max_w <= box_w:
            chosen = (font, lines, stroke, line_h)
            break
        size -= 2
    if chosen is None:
        font = _load_font(font_path, min_size)
        stroke = 1
        lines = _wrap_text(draw, text, font, box_w - 2, stroke)
        chosen = (font, lines, stroke, int(min_size * 1.08))
    font, lines, stroke, line_h = chosen
    total_h = line_h * len(lines)
    start_y = box_y + (box_h - total_h) // 2 + line_h // 2
    if slot.align == "left":
        x = box_x + stroke
        anchor = "lm"
    elif slot.align == "right":
        x = box_x + box_w - stroke
        anchor = "rm"
    else:
        x = box_x + box_w // 2
        anchor = "mm"
    for idx, line in enumerate(lines):
        y = start_y + idx * line_h
        draw.text(
            (x, y),
            line,
            font=font,
            fill=(255, 255, 255, 255),
            anchor=anchor,
            stroke_width=stroke,
            stroke_fill=(0, 0, 0, 255),
        )


def render_meme(
    template_path: str | Path,
    slots: list[TextSlot],
    texts: list[str],
    *,
    max_width: int = 480,
    max_bytes: int = 900_000,
    font_path: str = "",
) -> bytes | None:
    path = Path(template_path)
    if not path.is_file():
        return None
    resolved_font = resolve_font_path(font_path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        logger.warning("Failed to read template %s: %s", path, exc)
        return None
    parsed = _read_gif_frames(raw)
    if parsed is None:
        return None
    frames, durations = parsed
    width, height = frames[0].size
    if width > max_width:
        scale = max_width / width
        nw, nh = max_width, max(1, round(height * scale))
        frames = [f.resize((nw, nh), Image.Resampling.LANCZOS) for f in frames]
        width, height = nw, nh
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for slot, raw_text in zip(slots, texts):
        text = sanitize_meme_text(raw_text, max_chars=slot.max_chars)
        if not text:
            continue
        if slot.uppercase:
            text = text.upper()
        _draw_slot_text(draw, slot, text, width, height, resolved_font)
    for frame in frames:
        frame.alpha_composite(overlay)
    return _encode_gif_frames(frames, durations, max_bytes=max_bytes)


class MemeLibrary:
    """Persistent local library of meme GIF templates with dedupe and search."""

    def __init__(self, root: str | Path, *, max_templates: int = 300) -> None:
        self.root = Path(root)
        self.templates_dir = self.root / "templates"
        self.index_path = self.root / "index.json"
        self.max_templates = max_templates
        self._lock = threading.RLock()
        self._templates: dict[str, MemeTemplate] = {}
        self._load()

    def __len__(self) -> int:
        with self._lock:
            return len(self._templates)

    def _load(self) -> None:
        if not self.index_path.is_file():
            return
        try:
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read meme index %s: %s", self.index_path, exc)
            return
        entries = payload.get("templates") if isinstance(payload, dict) else payload
        if not isinstance(entries, list):
            return
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            tpl = MemeTemplate.from_dict(entry)
            if not tpl.id or not tpl.file:
                continue
            if not (self.templates_dir / tpl.file).is_file():
                continue
            self._templates[tpl.id] = tpl

    def _save(self) -> None:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            payload = {"version": 1, "templates": [t.to_dict() for t in self._templates.values()]}
            tmp = self.index_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.index_path)
        except OSError as exc:
            logger.warning("Failed to save meme index %s: %s", self.index_path, exc)

    def path_for(self, template: MemeTemplate) -> Path:
        return self.templates_dir / template.file

    def all(self) -> list[MemeTemplate]:
        with self._lock:
            return list(self._templates.values())

    def get(self, template_id: str) -> MemeTemplate | None:
        with self._lock:
            return self._templates.get(template_id)

    def find_by_source(self, source: str, source_id: str) -> MemeTemplate | None:
        with self._lock:
            for tpl in self._templates.values():
                if tpl.source == source and tpl.source_id == source_id:
                    return tpl
        return None

    def find_by_phash(self, phash: str, *, max_distance: int = 4) -> MemeTemplate | None:
        with self._lock:
            for tpl in self._templates.values():
                if tpl.phash and _hash_distance(tpl.phash, phash) <= max_distance:
                    return tpl
        return None

    def _evict_one(self) -> bool:
        candidates = [t for t in self._templates.values() if t.uses == 0 and t.score == 0]
        if not candidates:
            return False
        victim = min(candidates, key=lambda t: t.added_at)
        self._templates.pop(victim.id, None)
        try:
            self.path_for(victim).unlink(missing_ok=True)
        except OSError:
            pass
        return True

    def add(
        self,
        *,
        template_id: str,
        name: str,
        description: str = "",
        tags: list[str] | None = None,
        source: str = "upload",
        source_id: str = "",
        gif_bytes: bytes,
        slots: list[TextSlot] | None = None,
        box_count: int = 2,
        normalize: bool = True,
        max_width: int = 420,
        max_duration: float = 6.0,
        max_bytes: int = 1_200_000,
    ) -> MemeTemplate | None:
        with self._lock:
            if template_id in self._templates:
                return self._templates[template_id]
            if source and source_id and self.find_by_source(source, source_id) is not None:
                return None
            if normalize:
                normalized = normalize_gif(
                    gif_bytes,
                    max_width=max_width,
                    max_duration=max_duration,
                    max_bytes=max_bytes,
                )
                if normalized is None:
                    return None
                data, width, height = normalized
            else:
                info = _inspect_gif(gif_bytes)
                if info is None:
                    return None
                width, height, _ = info
                if len(gif_bytes) > max_bytes:
                    normalized = normalize_gif(
                        gif_bytes,
                        max_width=max_width,
                        max_duration=max_duration,
                        max_bytes=max_bytes,
                    )
                    if normalized is None:
                        return None
                    data, width, height = normalized
                else:
                    data = gif_bytes
            try:
                phash = perceptual_hash(data)
            except Exception:
                return None
            if self.find_by_phash(phash) is not None:
                return None
            if len(self._templates) >= self.max_templates and not self._evict_one():
                return None
            filename = f"{_safe_id(template_id)}.gif"
            try:
                self.templates_dir.mkdir(parents=True, exist_ok=True)
                (self.templates_dir / filename).write_bytes(data)
            except OSError as exc:
                logger.warning("Failed to store meme template %s: %s", template_id, exc)
                return None
            tpl = MemeTemplate(
                id=template_id,
                name=(name or template_id).strip()[:80],
                description=(description or "").strip()[:240],
                tags=[str(t).lower() for t in (tags or [])][:8],
                source=source,
                source_id=source_id,
                file=filename,
                width=width,
                height=height,
                slots=slots or default_slots(box_count),
                added_at=time.time(),
                phash=phash,
            )
            self._templates[template_id] = tpl
            self._save()
            return tpl

    def update_metadata(
        self,
        template_id: str,
        *,
        description: str | None = None,
        tags: list[str] | None = None,
    ) -> None:
        with self._lock:
            tpl = self._templates.get(template_id)
            if tpl is None:
                return
            if description:
                tpl.description = description.strip()[:240]
            if tags:
                tpl.tags = [str(t).lower() for t in tags][:8]
            self._save()

    def record_use(self, template_id: str) -> None:
        with self._lock:
            tpl = self._templates.get(template_id)
            if tpl is None:
                return
            tpl.uses += 1
            self._save()

    def record_reaction(self, template_id: str, delta: int = 1) -> None:
        with self._lock:
            tpl = self._templates.get(template_id)
            if tpl is None:
                return
            tpl.score += delta
            self._save()

    def remove(self, template_id: str) -> bool:
        with self._lock:
            tpl = self._templates.pop(template_id, None)
            if tpl is None:
                return False
            try:
                self.path_for(tpl).unlink(missing_ok=True)
            except OSError:
                pass
            self._save()
            return True

    def search(self, query: str, limit: int = 5) -> list[MemeTemplate]:
        q = (query or "").strip().lower()
        with self._lock:
            items = list(self._templates.values())
        if not q:
            items.sort(key=lambda t: (t.score, t.uses, t.added_at), reverse=True)
            return items[:limit]
        tokens = [tok for tok in re.split(r"[^a-z0-9]+", q) if tok]
        scored: list[tuple[float, float, MemeTemplate]] = []
        for tpl in items:
            hay = " ".join([tpl.id, tpl.name, tpl.description, " ".join(tpl.tags)]).lower()
            score = 0.0
            for tok in tokens:
                if tok in tpl.tags:
                    score += 3.0
                elif tok in tpl.name.lower():
                    score += 2.0
                elif tok in hay:
                    score += 1.0
            if score <= 0:
                continue
            score += min(tpl.uses, 10) * 0.05 + min(tpl.score, 20) * 0.05
            scored.append((score, tpl.added_at, tpl))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [tpl for _, _, tpl in scored[:limit]]

    def resolve(self, ref: str) -> MemeTemplate | None:
        key = (ref or "").strip()
        if not key:
            return None
        with self._lock:
            direct = self._templates.get(key)
            if direct is not None:
                return direct
            low = key.lower()
            for tpl in self._templates.values():
                if tpl.id.lower() == low or tpl.source_id == key or tpl.name.lower() == low:
                    return tpl
            if ":" not in key:
                for tpl in self._templates.values():
                    if tpl.id.lower().endswith(":" + low):
                        return tpl
        results = self.search(key, limit=1)
        return results[0] if results else None


def parse_imgflip_memes(payload: dict[str, Any]) -> list[dict[str, Any]]:
    memes = ((payload or {}).get("data") or {}).get("memes") or []
    out: list[dict[str, Any]] = []
    for item in memes:
        if not isinstance(item, dict):
            continue
        source_id = str(item.get("id") or "").strip()
        url = str(item.get("url") or "").strip()
        name = str(item.get("name") or "").strip()
        if not source_id or not url or not name:
            continue
        out.append(
            {
                "source_id": source_id,
                "name": name,
                "url": url,
                "width": int(item.get("width") or 0),
                "height": int(item.get("height") or 0),
                "box_count": int(item.get("box_count") or 2),
                "captions": int(item.get("captions") or 0),
            }
        )
    return out


def parse_reddit_posts(payload: dict[str, Any]) -> list[dict[str, Any]]:
    children = ((payload or {}).get("data") or {}).get("children") or []
    out: list[dict[str, Any]] = []
    for child in children:
        data = (child or {}).get("data") or {}
        if not isinstance(data, dict):
            continue
        if data.get("stickied") or data.get("over_18") or data.get("is_video"):
            continue
        url = str(data.get("url_overridden_by_dest") or data.get("url") or "").strip()
        if not url:
            continue
        low = url.lower().split("?", 1)[0]
        if low.endswith(".gifv"):
            url = url[: -len(".gifv")] + ".mp4"
            low = url.lower()
        if not (low.endswith(".gif") or low.endswith(".mp4")):
            continue
        title = str(data.get("title") or "").strip()
        post_id = str(data.get("id") or "").strip()
        if not post_id or not title:
            continue
        out.append(
            {
                "source_id": post_id,
                "name": title[:80],
                "title": title,
                "url": url,
                "score": int(data.get("score") or 0),
            }
        )
    return out


def parse_meme_api_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse meme-api.com responses (single post or {count, memes} list)."""
    if not isinstance(payload, dict):
        return []
    memes = payload.get("memes")
    if not isinstance(memes, list):
        memes = [payload]
    out: list[dict[str, Any]] = []
    for item in memes:
        if not isinstance(item, dict):
            continue
        if item.get("nsfw") or item.get("spoiler"):
            continue
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        low = url.lower().split("?", 1)[0]
        if low.endswith(".gifv"):
            url = url[: -len(".gifv")] + ".mp4"
            low = url.lower()
        if not (low.endswith(".gif") or low.endswith(".mp4")):
            continue
        title = str(item.get("title") or "").strip()
        post_link = str(item.get("postLink") or "").strip().rstrip("/")
        source_id = post_link.rsplit("/", 1)[-1] if post_link else hashlib.sha1(url.encode()).hexdigest()[:12]
        if not source_id or not title:
            continue
        out.append(
            {
                "source_id": source_id,
                "name": title[:80],
                "title": title,
                "url": url,
                "score": int(item.get("ups") or 0),
            }
        )
    return out


async def download_bytes(
    client: httpx.AsyncClient,
    url: str,
    *,
    max_bytes: int = 12 * 1024 * 1024,
    headers: dict[str, str] | None = None,
) -> bytes | None:
    try:
        async with client.stream("GET", url, timeout=25.0, follow_redirects=True, headers=headers) as resp:
            resp.raise_for_status()
            buf = bytearray()
            async for chunk in resp.aiter_bytes(65536):
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    logger.warning("Skipping oversized meme asset %s (> %d bytes)", url, max_bytes)
                    return None
        return bytes(buf)
    except Exception as exc:
        logger.warning("Meme asset download failed %s: %s", url, exc)
        return None


@dataclass
class DiscoveryResult:
    added: int = 0
    skipped: int = 0
    errors: int = 0
    templates: list[MemeTemplate] = field(default_factory=list)


class MemeDiscoverer:
    """Keyless discovery from Imgflip's free animated list and Reddit public JSON."""

    def __init__(self, library: MemeLibrary, config: BotConfig, http: httpx.AsyncClient) -> None:
        self.library = library
        self.config = config
        self.http = http

    async def discover(
        self,
        *,
        max_new: int | None = None,
        sources: list[str] | None = None,
    ) -> DiscoveryResult:
        limit = self.config.meme_discovery_max_new if max_new is None else max_new
        result = DiscoveryResult()
        if limit <= 0:
            return result
        active = sources or [s.strip().lower() for s in self.config.meme_sources.split(",") if s.strip()]
        for source in active:
            remaining = limit - result.added
            if remaining <= 0:
                break
            try:
                if source == "imgflip":
                    await self._discover_imgflip(result, remaining)
                elif source == "reddit":
                    await self._discover_reddit(result, remaining)
            except Exception:
                logger.exception("Meme discovery source %s failed", source)
                result.errors += 1
        return result

    async def _add_candidate(
        self,
        result: DiscoveryResult,
        *,
        template_id: str,
        name: str,
        description: str,
        tags: list[str],
        source: str,
        source_id: str,
        gif_bytes: bytes,
        box_count: int,
        normalize: bool,
    ) -> None:
        tpl = await asyncio.to_thread(
            self.library.add,
            template_id=template_id,
            name=name,
            description=description,
            tags=tags,
            source=source,
            source_id=source_id,
            gif_bytes=gif_bytes,
            box_count=box_count,
            normalize=normalize,
            max_width=self.config.meme_max_width,
            max_duration=self.config.meme_max_duration_seconds,
            max_bytes=self.config.meme_template_max_bytes,
        )
        if tpl is None:
            result.skipped += 1
            return
        result.added += 1
        result.templates.append(tpl)
        logger.info("Discovered meme template %s (%s) from %s", tpl.id, tpl.name, source)

    def _ffmpeg_available(self) -> bool:
        return (
            shutil.which(self.config.meme_ffmpeg_path) is not None
            or Path(self.config.meme_ffmpeg_path).is_file()
        )

    async def _discover_imgflip(self, result: DiscoveryResult, remaining: int) -> None:
        if not self._ffmpeg_available():
            logger.warning("ffmpeg unavailable; skipping Imgflip MP4 templates")
            result.errors += 1
            return
        resp = await self.http.get(IMGFLIP_MEMES_URL, timeout=25.0)
        resp.raise_for_status()
        candidates = parse_imgflip_memes(resp.json())
        for cand in candidates:
            if result.added >= remaining:
                break
            template_id = f"imgflip:{cand['source_id']}"
            if self.library.get(template_id) is not None:
                continue
            raw = await download_bytes(self.http, cand["url"], max_bytes=self.config.meme_max_download_bytes)
            if not raw:
                result.errors += 1
                continue
            gif = await asyncio.to_thread(
                convert_video_to_gif,
                raw,
                ffmpeg_path=self.config.meme_ffmpeg_path,
                max_width=self.config.meme_max_width,
                fps=self.config.meme_fps,
                max_duration=self.config.meme_max_duration_seconds,
            )
            if not gif:
                result.errors += 1
                continue
            await self._add_candidate(
                result,
                template_id=template_id,
                name=cand["name"],
                description=f"{cand['name']} meme template",
                tags=derive_tags(cand["name"]),
                source="imgflip",
                source_id=cand["source_id"],
                gif_bytes=gif,
                box_count=cand["box_count"],
                normalize=len(gif) > self.config.meme_template_max_bytes,
            )

    async def _fetch_reddit_candidates(
        self,
        subreddit: str,
        headers: dict[str, str],
    ) -> list[dict[str, Any]] | None:
        try:
            resp = await self.http.get(
                MEME_API_URL.format(subreddit=subreddit, count=25),
                headers=headers,
                timeout=25.0,
            )
            resp.raise_for_status()
            return parse_meme_api_payload(resp.json())
        except Exception as exc:
            logger.warning("meme-api fetch failed for r/%s: %s", subreddit, exc)
        try:
            resp = await self.http.get(
                REDDIT_HOT_URL.format(subreddit=subreddit),
                headers=headers,
                timeout=25.0,
            )
            resp.raise_for_status()
            return parse_reddit_posts(resp.json())
        except Exception as exc:
            logger.warning("Reddit fetch failed for r/%s: %s", subreddit, exc)
            return None

    async def _discover_reddit(self, result: DiscoveryResult, remaining: int) -> None:
        subreddits = [s.strip() for s in self.config.meme_reddit_subreddits.split(",") if s.strip()]
        headers = {"User-Agent": self.config.meme_reddit_user_agent}
        for subreddit in subreddits:
            if result.added >= remaining:
                break
            candidates = await self._fetch_reddit_candidates(subreddit, headers)
            if candidates is None:
                result.errors += 1
                continue
            if not candidates:
                continue
            for cand in candidates:
                if result.added >= remaining:
                    break
                template_id = f"reddit:{cand['source_id']}"
                if self.library.get(template_id) is not None:
                    continue
                raw = await download_bytes(
                    self.http,
                    cand["url"],
                    max_bytes=self.config.meme_max_download_bytes,
                    headers=headers,
                )
                if not raw:
                    result.errors += 1
                    continue
                if cand["url"].lower().split("?", 1)[0].endswith(".mp4"):
                    if not self._ffmpeg_available():
                        result.skipped += 1
                        continue
                    gif = await asyncio.to_thread(
                        convert_video_to_gif,
                        raw,
                        ffmpeg_path=self.config.meme_ffmpeg_path,
                        max_width=self.config.meme_max_width,
                        fps=self.config.meme_fps,
                        max_duration=self.config.meme_max_duration_seconds,
                    )
                    if not gif:
                        result.errors += 1
                        continue
                    normalize = len(gif) > self.config.meme_template_max_bytes
                else:
                    gif = raw
                    normalize = True
                await self._add_candidate(
                    result,
                    template_id=template_id,
                    name=cand["name"],
                    description=cand["title"],
                    tags=derive_tags(cand["title"]),
                    source="reddit",
                    source_id=cand["source_id"],
                    gif_bytes=gif,
                    box_count=2,
                    normalize=normalize,
                )
            await asyncio.sleep(1.0)


async def describe_template(
    llm: CloudMiniClient,
    gif_bytes: bytes,
    *,
    fallback_name: str,
    fallback_tags: list[str],
) -> tuple[str, list[str]]:
    try:
        prepared = encode_image_bytes(gif_bytes, max_edge=512, max_bytes=512_000, source_name="template.gif")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": prepared.data_url}},
                    {
                        "type": "text",
                        "text": (
                            "This is a meme GIF template. Reply with ONLY JSON: "
                            '{"description": "one short sentence describing what it shows and when to use it", '
                            '"tags": ["3-6 short lowercase keywords"]}'
                        ),
                    },
                ],
            }
        ]
        result = await llm.complete(messages, include_tools=False)
        text = (result.text or "").strip()
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return fallback_name, fallback_tags
        data = json.loads(match.group(0))
        description = str(data.get("description") or "").strip()[:240]
        tags = [str(t).strip().lower() for t in (data.get("tags") or []) if str(t).strip()][:8]
        return description or fallback_name, tags or fallback_tags
    except Exception as exc:
        logger.debug("Template describe failed: %s", exc)
        return fallback_name, fallback_tags
