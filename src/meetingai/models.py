"""Manifest data. All times are integer milliseconds on the presentation timeline."""

from dataclasses import asdict, dataclass, field

SCHEMA_VERSION = "1.0"
SCAN_VERSION = "6"


@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float

    @property
    def label(self) -> str:
        cx, cy = self.x + self.w / 2, self.y + self.h / 2
        horizontal = "left" if cx < 100 / 3 else "right" if cx > 200 / 3 else ""
        vertical = "top" if cy < 100 / 3 else "bottom" if cy > 200 / 3 else ""
        return "@" + ("-".join(filter(None, [vertical, horizontal])) or "center")


@dataclass
class AudioTrackInfo:
    index: int
    start_ms: int = 0
    end_ms: int = 0
    language: str = ""
    channels: int = 0


@dataclass
class VideoMeta:
    path: str
    size: int
    mtime_ns: int
    duration_ms: int
    width: int
    height: int
    fps: float
    vfr: bool = False
    rotation: int = 0
    hdr: bool = False
    audio_tracks: list[AudioTrackInfo] = field(default_factory=list)
    start_ms: int = 0
    video_duration_ms: int = 0

    @property
    def visual_duration_ms(self) -> int:
        return self.video_duration_ms or self.duration_ms


@dataclass
class ScreenState:
    start_ms: int
    end_ms: int
    kind: str = "scene"
    bbox: Rect | None = None


@dataclass
class Event:
    id: str
    kind: str
    start_ms: int
    end_ms: int
    bbox: Rect


@dataclass
class Word:
    start_ms: int
    end_ms: int
    text: str


@dataclass
class Segment:
    start_ms: int
    end_ms: int
    text: str
    words: list[Word] = field(default_factory=list)
    low_confidence: bool = False


@dataclass
class Frame:
    id: str
    t_ms: int
    kind: str
    path: str
    bbox: Rect | None = None


@dataclass
class UnchangedSpan:
    start_ms: int
    end_ms: int
    frame_id: str


@dataclass
class Chapter:
    start_ms: int
    end_ms: int
    path: str
    sheets: list[str]


@dataclass
class BriefManifest:
    run_id: str
    run_dir: str
    fingerprint: str
    video: VideoMeta
    status: str
    speech: str
    scan_fps: int
    min_flash_ms: int
    states: list[ScreenState]
    events: list[Event]
    frames: list[Frame]
    unchanged: list[UnchangedSpan]
    segments: list[Segment]
    sheets: list[str]
    timings_ms: dict[str, int]
    asr: dict = field(default_factory=dict)
    chapters: list[Chapter] = field(default_factory=list)
    stage_keys: dict[str, str] = field(default_factory=dict)
    stage_hits: dict[str, bool] = field(default_factory=dict)
    managed: bool = True
    cached: bool = False
    schema_version: str = SCHEMA_VERSION
    mode: str = "standard"
    pointers: list[dict] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    sensitive: bool = False

    def to_dict(self) -> dict:
        data = asdict(self)
        for obj in data["events"]:
            obj["label"] = Rect(**obj["bbox"]).label
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "BriefManifest":
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unknown manifest schema")

        def spatial(model, row):
            fields = dict(row)
            fields.pop("label", None)
            if fields.get("bbox"):
                fields["bbox"] = Rect(**fields["bbox"])
            return model(**fields)

        video = dict(data["video"])
        video["audio_tracks"] = [AudioTrackInfo(**t) for t in video["audio_tracks"]]
        return cls(
            **{
                **data,
                "video": VideoMeta(**video),
                "events": [spatial(Event, e) for e in data["events"]],
                "states": [spatial(ScreenState, s) for s in data["states"]],
                "frames": [spatial(Frame, f) for f in data["frames"]],
                "unchanged": [UnchangedSpan(**u) for u in data["unchanged"]],
                "chapters": [Chapter(**c) for c in data["chapters"]],
                "segments": [
                    Segment(**{**row, "words": [Word(**w) for w in row["words"]]})
                    for row in data["segments"]
                ],
            }
        )
