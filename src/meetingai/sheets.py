"""Build compact contact sheets while retaining native frames for offline look."""

from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import media
from .models import Event, Frame, VideoMeta
from .store import atomic_write
from .timecode import format_timecode


def _save(path: Path, image: Image.Image, quality: int) -> None:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality, subsampling=0)
    atomic_write(path, buffer.getvalue())


def _label(frame: Frame, flashes: list[Event]) -> str:
    text = f"{frame.id}  {format_timecode(frame.t_ms)}  [{frame.kind}]"
    if flashes:

        def distance(event: Event) -> int:
            return max(0, event.start_ms - frame.t_ms, frame.t_ms - event.end_ms)

        nearby = min(flashes, key=distance)
        if distance(nearby) <= 1500:
            text += f" *{nearby.id}"
    return text


def render_sheets(
    directory: Path,
    video: VideoMeta,
    frames: list[Frame],
    events: list[Event],
    *,
    sensitive: bool = False,
) -> list[str]:
    ratio = video.height / video.width
    cols = 3 if ratio <= 1 else (4 if ratio < 1.5 else 5)
    pitch = 1296 // cols
    width = pitch - 8
    height = max(1, min(700, int(width * ratio)))
    header = 24
    row = height + header + 8
    try:
        font = ImageFont.load_default(size=16 if cols == 3 else 13)
    except TypeError:  # Pillow 10.0 only has the fixed-size built-in font.
        font = ImageFont.load_default()

    if not sensitive:
        (directory / "frames").mkdir(exist_ok=True, parents=True)
    flashes = [e for e in events if e.kind == "flash"]
    sheets = []
    images = media.extract_frames(video, [frame.t_ms for frame in frames])
    for index, (frame, image) in enumerate(zip(frames, images, strict=True)):
        slot = index % 9
        if slot == 0:
            count = min(9, len(frames) - index)
            rows = (count + cols - 1) // cols
            sheet = Image.new("RGB", (pitch * cols, row * rows), "#0f141e")
            draw = ImageDraw.Draw(sheet)
        x, y = (slot % cols) * pitch + 4, (slot // cols) * row + 4
        draw.rectangle((x, y, x + width - 1, y + header - 1), fill="#202a39")
        draw.text((x + 6, y + 3), _label(frame, flashes), font=font, fill="#ffdb57")
        if not sensitive:
            _save(directory / frame.path, image, 92)
        image.thumbnail((width, height), Image.Resampling.LANCZOS)
        sheet.paste(
            image, (x + (width - image.width) // 2, y + header + (height - image.height) // 2)
        )
        if slot == count - 1:
            name = f"sheet-{len(sheets) + 1}.jpg"
            _save(directory / name, sheet, 90)
            sheets.append(name)
    return sheets
