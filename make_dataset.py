"""Build a larger image set by copying dataset/ several times.

100 images finish in about 2 seconds, which is too short to stop a worker node
mid-run (fault-tolerance demo) and too short for stable benchmark timings.
This copies every image `--copies` times under new names and writes a matching
labels.txt, so the master's accuracy report still works.

Usage (on the master node only):
    python3 make_dataset.py --copies 20 --out /root/bigset   # 2000 images
"""
import argparse
import csv
import os
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default=os.path.join(BASE_DIR, "dataset"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--copies", type=int, default=20)
    args = parser.parse_args()

    if args.copies < 1:
        raise SystemExit("--copies must be at least 1")
    src_labels = {}
    labels_path = os.path.join(args.src, "labels.txt")
    if os.path.exists(labels_path):
        with open(labels_path, encoding="utf-8") as f:
            src_labels = {row["filename"]: row["word"] for row in csv.DictReader(f)}

    images = sorted(n for n in os.listdir(args.src) if os.path.splitext(n)[1].lower() in IMAGE_EXTENSIONS)
    os.makedirs(args.out, exist_ok=True)
    labels = []
    for c in range(1, args.copies + 1):
        for name in images:
            stem, ext = os.path.splitext(name)
            new_name = f"c{c:03d}_{stem}{ext}"
            shutil.copyfile(os.path.join(args.src, name), os.path.join(args.out, new_name))
            if name in src_labels:
                labels.append((new_name, src_labels[name]))

    if labels:
        with open(os.path.join(args.out, "labels.txt"), "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "word"])
            writer.writerows(labels)
    print(f"Wrote {len(images) * args.copies} images ({len(labels)} labelled) to {args.out}")


if __name__ == "__main__":
    main()
