"""Evaluate Ultralytics VLM1 and VLX-Seek on identical NVIDIA preview frames."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import requests
from demo import CLIPS, HANDS, HERE, REV, SAMPLE_FPS, SOURCE_FPS, boxes, sample_frames, write_review
from PIL import Image
from vlx_ablation import MODELS, hand_boxes, iou, save, score

OFFICIAL = "Ultralytics VLM1 4B"
VLX = MODELS[1]
BUCKET = "https://huggingface.co/buckets/nvidia/human-1m-100k-oss/resolve/release-staging/oss_100k_v1/vendors/"


def timing(weights, frames, out):
    """Time serial proposal generation and selection separately on the same 14 cached input JPEGs."""
    import torch
    from inference import load_wedetect_proposals
    from vlx_seek_worker import VLXSeekWorker

    samples = [f for f in frames if f["frame"] in (75, 255)]
    results = {}
    candidates = {}
    for stage in ("proposals", "selection"):
        if stage == "selection":
            worker = VLXSeekWorker(str(weights / "VLX-Seek-1.5-10B"), device="cuda")
        for i, f in enumerate([samples[0], *samples]):
            key = f"{f['clip']}-{f['frame']:03}"
            with Image.open(out / f["image"]) as image:
                image.load()
                torch.cuda.synchronize()
                started = time.perf_counter()
                if stage == "proposals":
                    candidates[key] = load_wedetect_proposals(
                        image, str(weights / "wedetect_base_uni.pth"), device="cuda"
                    )
                else:
                    result = worker.detect(image, candidates[key][:100], HANDS, temperature=0, max_new_tokens=256)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
            if i:
                results.setdefault(key, {})[stage] = elapsed
                if stage == "selection" and hand_boxes(result) != f["predictions"][1]:
                    raise ValueError(f"Timing rerun disagrees with cached VLX result on {key}")
        print(f"Timed {stage} on {len(samples)} images", flush=True)
    save(out / "vlx-timings.json", results)


def reference_frames(root, source, frames):
    """Project tracked joints into preview coordinates using each matched episode's calibration."""
    import numpy as np
    import pyarrow.parquet as pq

    row = source["episode_index"]
    local = root / "pose-source" / (source["episode_id"] + ".parquet")
    local.parent.mkdir(exist_ok=True)
    path = local if local.exists() else local.with_suffix(".part")
    if path != local:
        with requests.get(BUCKET + source["data"], stream=True, timeout=90) as response:
            response.raise_for_status()
            with path.open("wb") as dest:
                for block in response.iter_content(2**20):
                    dest.write(block)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != source["sha256"]:
            raise ValueError(f"Unexpected dataset shard {path}")
    if path != local:
        path.replace(local)
    columns = ["frame_index", "timestamp"]
    for side in ("left", "right"):
        columns.extend([f"observation.state.hand_{side}_cam", f"{side}_hand_mask", f"{side}_hand_confidence"])
    table = pq.read_table(local, columns=columns, filters=[("episode_index", "=", row)])
    records = {r["frame_index"]: r for r in table.to_pylist()}
    native_h, native_w = source["shape"][:2]
    for f in frames:
        index = round(f["episode_seconds"] * SOURCE_FPS)
        record = records[index]
        if abs(record["timestamp"] - f["episode_seconds"]) > 0.5 / SOURCE_FPS:
            raise ValueError(f"Timestamp mismatch for {source['episode_id']} at {index}")
        f["episode_frame"] = index
        f["joints"] = {}
        for side in ("left", "right"):
            confidence = record[f"{side}_hand_confidence"]
            if not record[f"{side}_hand_mask"] or confidence == 0:
                continue
            pts = np.asarray(record[f"observation.state.hand_{side}_cam"], dtype=float).reshape(21, 3)
            if not np.isfinite(pts).all() or (pts[:, 2] <= 0).any():
                continue
            fx, fy, cx, cy = source["intrinsics"][:4]
            x, y, z = pts.T
            denom = z
            if source["projection"] == "double_sphere":
                xi, alpha = source["intrinsics"][4:]
                z1 = z + xi * np.linalg.norm(pts, axis=1)
                denom = alpha * np.sqrt(x * x + y * y + z1 * z1) + (1 - alpha) * z1
            uv = np.column_stack(
                ((fx * x / denom + cx) * f["width"] / native_w, (fy * y / denom + cy) * f["height"] / native_h)
            )
            if np.isfinite(uv).all() and (uv >= 0).all() and (uv < [f["width"], f["height"]]).all():
                f["joints"][side + "_hand"] = uv.round(2).tolist()


def summarize(frames, model):
    """Compute metrics only on complete two-hand references. Missing predictions invalidate a cohort."""
    refs = {}
    for f in frames:
        if len(f.get("joints", {})) == 2:
            refs.setdefault(f["clip"], {})[str(f["frame"])] = {
                label: [min(x), min(y), max(x), max(y)] for label, pts in f["joints"].items() for x, y in [zip(*pts)]
            }
    eligible = [f for f in frames if str(f["frame"]) in refs.get(f["clip"], {})]
    if not eligible or any(f["predictions"][model] is None for f in eligible):
        return None
    result = score(eligible, refs, model)
    inside = swapped = 0
    for f in eligible:
        reference = refs[f["clip"]][str(f["frame"])]
        mistaken = 0
        for label, joints in f["joints"].items():
            candidates = [b["xyxy"] for b in f["predictions"][model] if b["label"] == label]
            opposite = reference["right_hand" if label == "left_hand" else "left_hand"]
            mistaken += bool(candidates) and max(iou(b, reference[label]) for b in candidates) < 0.5 <= max(
                iou(b, opposite) for b in candidates
            )
            inside += max(
                (sum(x1 <= x <= x2 and y1 <= y <= y2 for x, y in joints) for x1, y1, x2, y2 in candidates), default=0
            )
        swapped += mistaken == 2
    result["both_hands_swapped_frames"] = swapped
    result["joint_coverage"] = inside / (21 * result["reference_hands"])
    return result


def main():
    """Build the pose-based report or benchmark the VLX pipeline independently of cloud availability."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["timing", "report"])
    parser.add_argument("--root", type=Path, default=Path.home() / "datasets/ultralytics-ego-hands")
    parser.add_argument("--weights", type=Path, default=Path("resources"))
    args = parser.parse_args()
    root = args.root
    out = root / "official-vs-vlx"
    out.mkdir(exist_ok=True)
    ablation = root / f"vlx-seek-ablation-{SAMPLE_FPS}fps"
    frames = sample_frames(root)
    for f in frames:
        raw = ablation / "raw" / f"{f['clip']}-{f['frame']:03}-k100.json"
        f["predictions"] = [None, hand_boxes(json.loads(raw.read_text()))]
    if args.stage == "timing":
        timing(args.weights, frames, out)
        return
    sources = json.loads((HERE / "pose_sources.json").read_text())
    official = root / f"vlm-4b-{SAMPLE_FPS}fps"
    for f in frames:
        raw = official / "raw" / f"{f['clip']}-{f['frame']:03}.json"
        pred = boxes(json.loads(raw.read_text()), "vlm-4b", HANDS, f["width"], f["height"]) if raw.exists() else None
        f["predictions"][0] = pred
    for clip, src in sources.items():
        if src.get("projection"):
            reference_frames(root, src, [f for f in frames if f["clip"] == clip])
    groups = {"all": frames, "gloves": [f for f in frames if f["clip"].startswith(("demo_013", "demo_018"))]}
    metrics = {key: [summarize(group, i) for i in range(2)] for key, group in groups.items()}
    timing_file = out / "vlx-timings.json"
    timings = {}
    if timing_file.exists():
        vlx_times = json.loads(timing_file.read_text())
        timings[VLX] = [sum(t.values()) for t in vlx_times.values()]
        api_log = official / "timings.jsonl"
        if api_log.exists():
            api_times = {
                f"{r['clip']}-{r['frame']:03}": r["seconds"] for r in map(json.loads, api_log.read_text().splitlines())
            }
            if vlx_times.keys() <= api_times.keys():
                timings[OFFICIAL] = [api_times[k] for k in vlx_times]
    latency = {
        name: {"n": len(values), "median_s": statistics.median(values), "mean_s": statistics.mean(values)}
        for name, values in timings.items()
    }
    payload = {
        "models": [OFFICIAL, VLX],
        "clips": {clip: value[0] for clip, value in CLIPS.items()},
        "revision": REV,
        "sample_fps": SAMPLE_FPS,
        "frames": frames,
        "pose_sources": sources,
        "metrics": metrics,
        "latency": latency,
        "prompt": HANDS,
    }
    save(
        out / "metrics.json",
        {
            "models": [OFFICIAL, VLX],
            "reference": "Per-hand tight axis-aligned extent of 21 NVIDIA joints projected into the source JPEG",
            "eligible": "Both tracked hands have all 21 joints in the image",
            "match_iou": 0.5,
            "metrics": metrics,
            "latency": latency,
        },
    )
    write_review(out, payload)


if __name__ == "__main__":
    main()
