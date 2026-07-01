"""No-key dataset preparation: Zhaosxian/SteelDefectX (Hugging Face) → YOLO-seg layout.

SteelDefectX is a CC-BY-4.0 steel surface-defect dataset (25 classes): per-image RGB + a binary
defect mask + a per-image class label and natural-language description. We pull it via the Hub's
**auto-converted Parquet** branch — 2 files (train + validation) instead of 15k+ raw files, which
sidesteps the unauthenticated per-file rate limit entirely. Then we convert to the Ultralytics
YOLO **segmentation** layout (polygons extracted from the binary masks):

    <out>/
      images/{train,val}/*.jpg
      labels/{train,val}/*.txt        # "<cls> x1 y1 x2 y2 ..." normalized polygons
      data.yaml
      descriptions.json               # class -> natural-language description (for the LLM report)

In the Parquet, images (.jpg) and masks (.png) are separate rows sharing a filename stem; we pair
them by stem and read each image's class from the dataset's text annotations (100% coverage).

Run:  python -m steel_studio.data_steel --out data/steel   (no API key)
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

REPO_ID = "Zhaosxian/SteelDefectX"
# Auto-converted Parquet (verified public, unauthenticated) — 1 file per split.
PARQUET_URL = {
    "train": f"https://huggingface.co/api/datasets/{REPO_ID}/parquet/default/train/0.parquet",
    "val": f"https://huggingface.co/api/datasets/{REPO_ID}/parquet/default/validation/0.parquet",
}
RESOLVE = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main"
TEXT = {"train": "train-text.json", "val": "val-text.json"}
MIN_CONTOUR_AREA = 12  # px² — drop speckle noise in masks


def _fetch(url: str, dest: Path) -> Path:
    """Download `url` to `dest` (cached). urllib follows HF's redirects; a UA avoids 403s."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "steel-defect-studio/0.1"})
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        f.write(r.read())
    return dest


def _polygons_from_array(mask) -> list[list[float]]:
    """Grayscale mask ndarray → list of normalized polygons (flattened [x1,y1,...])."""
    import cv2

    if mask is None:
        return []
    h, w = mask.shape[:2]
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys: list[list[float]] = []
    for c in contours:
        if cv2.contourArea(c) < MIN_CONTOUR_AREA:
            continue
        eps = 0.005 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        poly = []
        for x, y in approx:
            poly.extend([min(max(x / w, 0.0), 1.0), min(max(y / h, 0.0), 1.0)])
        polys.append(poly)
    return polys


def _mask_to_polygons(mask_path) -> list[list[float]]:
    """Read a binary mask from disk → normalized polygons (used by tests)."""
    import cv2

    return _polygons_from_array(cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE))


def prepare(out_dir: str | Path) -> Path:
    import cv2
    import numpy as np
    import pyarrow.parquet as pq

    out = Path(out_dir)
    cache = out / "_cache"
    descs = json.loads(
        _fetch(f"{RESOLVE}/class_descriptions.json", cache / "class_descriptions.json")
        .read_text(encoding="utf-8")
    )
    names = list(descs.keys())
    cls_idx = {n: i for i, n in enumerate(names)}

    for hf_split, yolo_split in (("train", "train"), ("val", "val")):
        pq_path = _fetch(PARQUET_URL[hf_split], cache / f"{hf_split}.parquet")
        text = json.loads(
            _fetch(f"{RESOLVE}/{TEXT[hf_split]}", cache / TEXT[hf_split]).read_text(encoding="utf-8")
        )
        img2cls = {r["image_name"]: r["class_name"] for r in text}

        table = pq.read_table(pq_path)
        col = table.column("image")
        images: dict[str, tuple[str, bytes]] = {}
        masks: dict[str, bytes] = {}
        for i in range(table.num_rows):
            rec = col[i].as_py()
            path, data = rec["path"], rec["bytes"]
            stem = Path(path).stem
            if path.lower().endswith(".png"):
                masks[stem] = data
            else:
                images[stem] = (path, data)

        img_out = out / "images" / yolo_split
        lbl_out = out / "labels" / yolo_split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        n = 0
        for stem, (fname, data) in images.items():
            cls_name = img2cls.get(fname)
            if cls_name is None or cls_name not in cls_idx:
                continue
            cls = cls_idx[cls_name]
            (img_out / fname).write_bytes(data)
            polys = []
            if stem in masks:
                arr = cv2.imdecode(np.frombuffer(masks[stem], np.uint8), cv2.IMREAD_GRAYSCALE)
                polys = _polygons_from_array(arr)
            lines = [f"{cls} " + " ".join(f"{v:.6f}" for v in p) for p in polys]
            (lbl_out / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            n += 1
        print(f"[data] {yolo_split}: {n} images")

    (out / "descriptions.json").write_text(
        json.dumps(descs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    data_yaml = out / "data.yaml"
    data_yaml.write_text(
        "\n".join([
            f"path: {out.resolve().as_posix()}",
            "train: images/train",
            "val: images/val",
            f"nc: {len(names)}",
            f"names: {names}",
        ]) + "\n",
        encoding="utf-8",
    )
    print(f"[data] {len(names)} classes")
    print(f"[data] wrote {data_yaml}")
    return data_yaml


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare SteelDefectX as YOLO-seg via Parquet (no key).")
    ap.add_argument("--out", default="data/steel")
    args = ap.parse_args()
    path = prepare(args.out)
    print(f"\nSet in configs/dataset.yaml ->  local_path: \"{path.parent.as_posix()}\"")


if __name__ == "__main__":
    main()
