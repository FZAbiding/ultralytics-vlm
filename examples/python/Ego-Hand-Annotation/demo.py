"""Sample NVIDIA ego clips, run a grounding model, and build a local box review page."""

import argparse
import base64
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import requests
from PIL import Image

REV = "7e312e654818d1e0d3ebec3b78e50ee833b429f8"
SOURCE = f"https://huggingface.co/datasets/nvidia/PhysicalAI-Human-1M-100K/resolve/{REV}/preview"
HERE = Path(__file__).resolve().parent
BUS = HERE.parents[2] / "ultralytics/assets/bus.jpg"
SOURCE_FPS = 30
SAMPLE_FPS = 2
FRAME_STEP = SOURCE_FPS // SAMPLE_FPS
FRAME_DIR = f"frames-{SAMPLE_FPS}fps"
CLIPS = {
    "demo_013_ea727f9c_main": (
        "装配电路板 · 灰色手套",
        24.5,
        "89eb1456c5c8e2191a56b9b16cf8806f75e8c180a39896641018a4012f524a52",
    ),
    "demo_018_1b8cad25_main": (
        "黄瓜整枝 · 白色手套",
        7.0,
        "7c9844dab27fc1c166f03bbb76590303827bc82555ff05c6dfc7c65e2de2a427",
    ),
    "demo_008_bfe1eaff_main": (
        "万用表 · 裸手对照",
        28.0,
        "0bbd4391907f25c28b5466795131c7ebda8109eed01089bb93a417899e265032",
    ),
    "demo_004_c6d2b468_main": (
        "打磨牙冠 · 近距离工具操作",
        75.0,
        "37103d47ea899f48b36a181693411222457af207172e6313050913311478b1ff",
    ),
    "demo_001_0b4a67b0_main": (
        "缝制蕾丝 · 缝纫机台",
        69.0,
        "b8ce1beb64c14100dd2661fbfa15ebb608c3c96a0ff20720763c5c325c62b21d",
    ),
    "demo_009_5db6c694_main": (
        "封装纸箱 · 纸箱遮挡",
        165.5,
        "50ea80a7637793aada484c3bf48f429a9e7df2e0c42e1457f6c4c01481174e4a",
    ),
    "demo_012_10b79695_main": (
        "采摘番茄 · 枝叶遮挡",
        48.0,
        "60555fcf211d9eab4a79203ac0a91962b8a49f38cd70ba9ecd7ce51a6290373d",
    ),
}
HANDS = [
    "camera wearer's own left hand, bare or wearing a glove",
    "camera wearer's own right hand, bare or wearing a glove",
]
LOCAL_MODEL = "Qwen3-VL-4B-Instruct-Q4_K_M"
LOCAL_URL = "http://127.0.0.1:8097/v1/chat/completions"


def prepare(root):
    """Fetch pinned 12-second, 30 FPS previews and decode at the requested sample cadence."""
    for clip, (_, _, digest) in CLIPS.items():
        video = root / "source" / f"{clip}.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        if not video.exists():
            response = requests.get(f"{SOURCE}/videos/{clip}.mp4", timeout=60)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != digest:
                raise ValueError(f"Unexpected download for {clip}")
            video.write_bytes(response.content)
        if hashlib.sha256(video.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected local video at {video}")
        frames = root / FRAME_DIR / clip
        frames.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(video),
                "-vf",
                rf"select=not(mod(n\,{FRAME_STEP}))",
                "-fps_mode",
                "passthrough",
                "-enc_time_base",
                f"1:{SOURCE_FPS}",
                "-frame_pts",
                "1",
                "-q:v",
                "2",
                str(frames / "%03d.jpg"),
            ],
            check=True,
        )


def local_prompt(classes):
    """Describe the coordinate system and anatomical handedness for Qwen grounding."""
    labels = ["left_hand", "right_hand"] if classes == HANDS else classes
    prompt = (
        "Detect " + ", ".join(labels) + '. Output only a JSON array of objects with "label" and '
        '"bbox_2d" [xmin, ymin, xmax, ymax] normalized to 0..1000. Return [] if none are visible.'
    )
    if classes == HANDS:
        prompt += (
            " This is an egocentric image. Use the camera wearer's anatomical left and right. Include gloves. "
            "Box only the visible hand from wrist to fingertips, excluding tools and forearms. "
            "Omit hidden hands and other people's hands."
        )
    return prompt


def predict(image, classes, model, client=requests):
    """Return the unmodified model response for one uploaded JPEG."""
    if model == "vlm-4b":
        key = os.getenv("ULTRALYTICS_API_KEY")
        if not key:
            path = Path.home() / ".config/ultralytics-vlm/api-key"
            if path.is_file():
                key = path.read_text().strip()
        if not key:
            settings = Path(os.getenv("YOLO_CONFIG_DIR", Path.home() / ".config/Ultralytics")) / "settings.json"
            key = json.loads(settings.read_text()).get("api_key") if settings.is_file() else None
        if not key:
            raise SystemExit("Set ULTRALYTICS_API_KEY or provide ~/.config/ultralytics-vlm/api-key.")
        with image.open("rb") as file:
            response = client.post(
                "https://api.ultralytics.com/v1/predict",
                headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
                data={"model": model, "classes": classes},
                files={"file": file},
                timeout=150,
            )
    else:
        data = base64.b64encode(image.read_bytes()).decode()
        content = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
            {"type": "text", "text": local_prompt(classes)},
        ]
        schema = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "enum": ["left_hand", "right_hand"] if classes == HANDS else classes},
                    "bbox_2d": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "integer", "minimum": 0, "maximum": 1000},
                    },
                },
                "required": ["label", "bbox_2d"],
                "additionalProperties": False,
            },
        }
        response = requests.post(
            LOCAL_URL,
            json={
                "model": LOCAL_MODEL,
                "messages": [{"role": "user", "content": content}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "detections", "schema": schema}},
                "temperature": 0,
                "max_tokens": 480,
            },
            timeout=240,
        )
    response.raise_for_status()
    return response.json()


def boxes(response, model, classes, width, height):
    """Convert each backend's native coordinates to original JPEG pixel xyxy."""
    labels = ["left_hand", "right_hand"] if classes == HANDS else classes
    if model == "vlm-4b":
        (image,) = response["images"]
        if response["metadata"]["model"] != model or image["shape"] != [height, width]:
            raise ValueError("Unexpected model or image shape in Platform response")
        results = image["results"]
        if any(not 0 <= item["class"] < len(classes) or item["name"] != classes[item["class"]] for item in results):
            raise ValueError("Platform response class differs from the requested prompt")
        items = [(labels[item["class"]], [item["box"][k] for k in ("x1", "y1", "x2", "y2")]) for item in results]
    else:
        answer = response["choices"][0]["message"]["content"]
        items = []
        for item in json.loads(answer):
            x1, y1, x2, y2 = item["bbox_2d"]
            items.append(
                (item["label"], [x1 * width / 1000, y1 * height / 1000, x2 * width / 1000, y2 * height / 1000])
            )
    result = []
    for label, box in items:
        x1, y1, x2, y2 = box
        if label not in labels:
            raise ValueError(f"Unexpected label {label}")
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid box {box}")
        result.append({"label": label, "xyxy": [round(v, 2) for v in box]})
    return result


def sample_frames(root):
    """List the identical source JPEGs used by each backend, independent of model responses."""
    frames = []
    for clip, (_, start, _) in CLIPS.items():
        for index in range(0, 12 * SOURCE_FPS, FRAME_STEP):
            path = Path(FRAME_DIR) / clip / f"{index:03}.jpg"
            with Image.open(root / path) as image:
                width, height = image.size
            seconds = index / SOURCE_FPS
            frames.append(
                {
                    "clip": clip,
                    "frame": index,
                    "seconds": seconds,
                    "episode_seconds": start + seconds,
                    "image": f"../{path}",
                    "width": width,
                    "height": height,
                }
            )
    return frames


def run(root, model, smoke_only, client=requests):
    """Keep successful predictions on disk and render a viewer after a complete run."""
    out = root / f"{model}-{SAMPLE_FPS}fps"
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with Image.open(BUS) as bus:
        smoke = {"clip": "bus", "frame": 0, "image": str(BUS), "seconds": 0, "width": bus.width, "height": bus.height}
    records = [] if smoke_only else sample_frames(root)
    for record in [smoke, *records]:
        clip, source_frame = record["clip"], record["frame"]
        classes = ["person", "bus"] if clip == "bus" else HANDS
        image = out / record["image"]
        w, h = record["width"], record["height"]
        cache = raw / f"{clip}-{source_frame:03}.json"
        if cache.exists():
            detections = boxes(json.loads(cache.read_text()), model, classes, w, h)
        else:
            for attempt in range(4):
                try:
                    started = time.perf_counter()
                    reply = predict(image, classes, model, client)
                    break
                except requests.HTTPError as exc:
                    r = exc.response
                    transient = r.status_code in {429, 502, 503, 504}
                    temporary_checkpoint = r.status_code == 403 and r.headers.get("x-vercel-mitigated") == "challenge"
                    if attempt == 3 or not (transient or temporary_checkpoint):
                        raise
                    delay = max(
                        (30 if temporary_checkpoint else 5) * (attempt + 1), int(r.headers.get("Retry-After", 0))
                    )
                    print(f"Platform HTTP {r.status_code}, retry in {delay}s", flush=True)
                    time.sleep(delay)
            elapsed = time.perf_counter() - started
            detections = boxes(reply, model, classes, w, h)
            temp = cache.with_suffix(".tmp")
            temp.write_text(json.dumps(reply, ensure_ascii=False))
            temp.replace(cache)
            with (out / "timings.jsonl").open("a") as log:
                print(json.dumps({"clip": clip, "frame": source_frame, "seconds": elapsed}), file=log)
            if model == "vlm-4b":
                time.sleep(3.2)  # Platform predict limit is 20 requests per minute.
        print(f"{model} {clip} {record['seconds']:g}s: {len(detections)} boxes", flush=True)
        if clip == "bus":
            if not {"bus", "person"}.issubset({obj["label"] for obj in detections}):
                raise ValueError(f"Check smoke prediction in {cache}")
            continue
        record["boxes"] = detections
    if records:
        report = {
            "model": model,
            "revision": REV,
            "sample_fps": SAMPLE_FPS,
            "prompt": HANDS if model == "vlm-4b" else local_prompt(HANDS),
            "clips": {k: v[0] for k, v in CLIPS.items()},
            "frames": records,
        }
        write_review(out, report)


def write_review(out, report):
    """Publish the annotation JSON and its standalone review page from the same payload."""
    data = json.dumps(report, ensure_ascii=False, indent=2)
    (out / "annotations.json").write_text(data)
    (out / "index.html").write_text(
        (HERE / "review.html").read_text().replace("__REPORT__", data.replace("<", "\\u003c"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "smoke", "annotate"])
    parser.add_argument("--root", type=Path, default=Path.home() / "datasets/ultralytics-ego-hands")
    parser.add_argument("--model", choices=["vlm-4b", LOCAL_MODEL], default="vlm-4b")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.root)
    else:
        with requests.Session() as client:
            run(args.root, args.model, args.stage == "smoke", client)
