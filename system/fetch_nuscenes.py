"""Download only the nuScenes images GoldenViewVQA references.

The task ships image paths rather than images, and the development and test
splits together reference 438 unique files. The full nuScenes distribution is
around 300 GB, which is not needed.

The `motional-nuscenes` S3 bucket is publicly readable and requires no
credentials. Its `keyframes` archives, 44.9 GB across ten files, contain exactly
the `samples/` tree the task refers to. Each archive is streamed through `tar`
with an explicit member list, so only the wanted files are written to disk and
the rest of the stream is discarded. Total on-disk cost is about 92 MB.

Images are covered by the nuScenes terms of use, which are non-commercial.

Usage:
    python fetch_nuscenes.py --data /path/to/GoldenViewVQA/data --out ./nuscenes
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://motional-nuscenes.s3.amazonaws.com/public/v1.0"
ARCHIVES = [f"v1.0-trainval{i:02d}_keyframes.tgz" for i in range(1, 11)]


def needed_paths(data_dir):
    """Every distinct image path referenced by either split."""
    paths = set()
    for fn in ("eval.jsonl", "test_inputs.jsonl"):
        p = Path(data_dir) / fn
        if not p.exists():
            continue
        for line in open(p):
            if not line.strip():
                continue
            for v in (json.loads(line).get("views") or {}).values():
                paths.add(v)
    return sorted(paths)


def pull(archive, listfile, out_dir):
    """Stream one archive through tar, keeping only the listed members."""
    url = f"{BASE}/{archive}"
    cmd = (f"curl -sL --retry 3 --max-time 5400 '{url}' | "
           f"tar -xzf - -C '{out_dir}' -T '{listfile}' --ignore-failed-read")
    t0 = time.time()
    subprocess.run(["bash", "-c", cmd], check=False,
                   stderr=subprocess.DEVNULL)
    have = len(list(Path(out_dir).rglob("*.jpg")))
    print(f"  {archive:34s} {time.time()-t0:6.0f}s   images so far: {have}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True,
                    help="GoldenViewVQA data/ directory")
    ap.add_argument("--out", default="./nuscenes",
                    help="where the samples/ tree is written")
    ap.add_argument("--workers", type=int, default=5,
                    help="archives fetched in parallel")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    want = needed_paths(args.data)
    if not want:
        sys.exit(f"no image paths found under {args.data}")

    listfile = out / "wanted.txt"
    listfile.write_text("\n".join(want) + "\n")
    print(f"need {len(want)} images; streaming {len(ARCHIVES)} archives "
          f"({44.9:.1f} GB over the network, about 92 MB kept)", flush=True)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(lambda a: pull(a, str(listfile), str(out)), ARCHIVES))

    have = {str(p.relative_to(out)) for p in out.rglob("*.jpg")}
    missing = [w for w in want if w not in have]
    print(f"\ndone in {time.time()-t0:.0f}s")
    print(f"  have {len(have)} of {len(want)} needed, {len(missing)} missing")
    if missing:
        print("  first missing:", missing[:3])
        (out / "missing.json").write_text(json.dumps(missing))


if __name__ == "__main__":
    sys.exit(main())
