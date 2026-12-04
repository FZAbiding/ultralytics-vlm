"""Compare native VLX-Seek detections at two proposal budgets on the existing ego-hand frames."""

import argparse
import json
import re
from pathlib import Path

from demo import CLIPS, HANDS, HERE, LOCAL_MODEL, REV, SAMPLE_FPS, sample_frames, write_review
from PIL import Image

BUDGETS = (100, 25)
MODELS = [LOCAL_MODEL, *(f"VLX-Seek 1.5-10B · K={k}" for k in BUDGETS)]


def save(path, value):
    """Publish each completed result atomically for resumable single-process inference."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def iou(a, b):
    """Compute intersection over union in original image pixels."""
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return area / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area)


def hand_boxes(raw):
    """Preserve all selected targets and normalize anatomical hand labels for scoring."""
    result = []
    for item in raw["result_bbox_list"]:
        match = re.findall(r"\b(left|right)\b", item["label"].lower().replace("_", " "))
        if len(set(match)) != 1:
            raise ValueError(f"Cannot map VLX label {item['label']!r}")
        result.append({"label": match[0] + "_hand", "xyxy": [item[key] for key in ("xmin", "ymin", "xmax", "ymax")]})
    return result


def score(frames, references, model):
    """Match at most one prediction per reference hand and count duplicate predictions as false positives."""
    tp = predicted = visible = reviewed = 0
    overlaps = []
    for frame in frames:
        hands = references.get(frame["clip"], {}).get(str(frame["frame"]))
        if hands is None:
            continue
        reviewed += 1
        boxes = frame["predictions"][model]
        predicted += len(boxes)
        visible += len(hands)
        for label, box in hands.items():
            best = max((iou(b["xyxy"], box) for b in boxes if b["label"] == label), default=0)
            tp += best >= 0.5
            overlaps.append(best)
    return {
        "frames": reviewed,
        "reference_hands": visible,
        "tp": tp,
        "fp": predicted - tp,
        "fn": visible - tp,
        "precision": tp / predicted if predicted else 0,
        "recall": tp / visible,
        "mean_reference_iou": sum(overlaps) / visible,
    }


def main():
    """Cache proposals once, reuse the official worker, and render a joined report by source frame ID."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["proposals", "infer", "report"])
    parser.add_argument("--root", type=Path, default=Path.home() / "datasets/ultralytics-ego-hands")
    parser.add_argument("--weights", type=Path, default=Path("resources"))
    args = parser.parse_args()
    baseline = args.root / f"{LOCAL_MODEL}-{SAMPLE_FPS}fps" / "annotations.json"
    models = MODELS[1:]
    if args.stage == "report" and baseline.is_file():
        report = json.loads(baseline.read_text())
        report["baseline_prompt"] = report.pop("prompt")
        models = [report.pop("model"), *models]
        frames = report["frames"]
    else:
        frames = sample_frames(args.root)
        report = {
            "revision": REV,
            "sample_fps": SAMPLE_FPS,
            "clips": {k: v[0] for k, v in CLIPS.items()},
            "frames": frames,
        }
    out = args.root / f"vlx-seek-ablation-{SAMPLE_FPS}fps"
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if args.stage == "proposals":
        from inference import load_wedetect_proposals
    elif args.stage == "infer":
        from vlx_seek_worker import VLXSeekWorker

        worker = None
    for index, frame in enumerate(frames, 1):
        stem = f"{frame['clip']}-{frame['frame']:03}"
        proposals = raw / f"{stem}-proposals.json"
        image_path = out / frame["image"]
        if args.stage == "proposals":
            if not proposals.exists():
                with Image.open(image_path) as image:
                    candidates = load_wedetect_proposals(
                        image.convert("RGB"), str(args.weights / "wedetect_base_uni.pth"), device="cuda"
                    )
                save(proposals, candidates)
        else:
            candidates = json.loads(proposals.read_text())
            if args.stage == "report":
                predictions = [frame.pop("boxes")] if "boxes" in frame else []
            for k in BUDGETS:
                path = raw / f"{stem}-k{k}.json"
                if args.stage == "infer" and not path.exists():
                    if worker is None:
                        worker = VLXSeekWorker(str(args.weights / "VLX-Seek-1.5-10B"), device="cuda")
                    with Image.open(image_path) as image:
                        result = worker.detect(image, candidates[:k], HANDS, temperature=0, max_new_tokens=256)
                    if result["completion_tokens"] >= 256:
                        raise RuntimeError(f"Truncated response on {stem} K={k}")
                    save(path, result)
                if args.stage == "report":
                    predictions.append(hand_boxes(json.loads(path.read_text())))
            if args.stage == "report":
                frame["predictions"] = predictions
        if index % 8 == 0:
            print(f"{args.stage}: {index}/{len(frames)}", flush=True)
    if args.stage == "report":
        references = json.loads((HERE / "reference_boxes.json").read_text())
        report.update(models=models, proposal_budgets=BUDGETS, vlx_categories=HANDS)
        clips = report["clips"]
        gloved = {clip: refs for clip, refs in references.items() if clip.startswith(("demo_013_", "demo_018_"))}
        summary = {}
        for i, name in enumerate(models):
            totals = {clip: sum(len(f["predictions"][i]) for f in frames if f["clip"] == clip) for clip in clips}
            summary[name] = {
                "boxes_by_clip": totals,
                "total_boxes": sum(totals.values()),
                **score(frames, references, i),
                "gloved_reference_subset": score(frames, gloved, i),
            }
        for k, name in zip(BUDGETS, MODELS[1:]):
            covered = 0
            for clip, subset in references.items():
                for frame_id, hands in subset.items():
                    candidates = json.loads((raw / f"{clip}-{int(frame_id):03}-proposals.json").read_text())[:k]
                    covered += sum(any(iou(ref, box) >= 0.5 for box in candidates) for ref in hands.values())
            summary[name]["reference_hands_with_proposal"] = covered
        report["references"] = references
        report["metrics"] = summary
        save(out / "metrics.json", summary)
        write_review(out, report)


if __name__ == "__main__":
    main()
