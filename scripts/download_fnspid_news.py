from __future__ import annotations

import argparse
import hashlib
import logging
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_url


REPO_ID = "Zihan1004/FNSPID"
REPO_TYPE = "dataset"
FILENAME = "Stock_news/nasdaq_exteral_data.csv"
EXPECTED_SIZE_GB = 23.2


def gb(num_bytes: int) -> float:
    return num_bytes / 1024**3


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def configure_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def remote_size(url: str) -> int | None:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        size = response.headers.get("Content-Length")
        return int(size) if size else None


def sha256_file(path: Path, block_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, target: Path, expected_size: int | None, max_attempts: int = 200) -> None:
    part = target.with_suffix(target.suffix + ".part")
    stalled_attempts = 0

    for attempt in range(1, max_attempts + 1):
        existing = part.stat().st_size if part.exists() else 0
        if expected_size and existing >= expected_size:
            break

        headers = {}
        mode = "wb"
        if existing:
            headers["Range"] = f"bytes={existing}-"
            mode = "ab"
            logging.info(
                "Resuming partial download at %.2f GB (attempt %s/%s)",
                gb(existing),
                attempt,
                max_attempts,
            )

        request = urllib.request.Request(url, headers=headers)
        started = time.monotonic()
        last_log = started
        downloaded = existing

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if existing and response.status != 206:
                    logging.warning("Server did not resume; restarting partial file")
                    existing = 0
                    downloaded = 0
                    mode = "wb"

                with part.open(mode) as handle:
                    while True:
                        chunk = response.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if now - last_log >= 30:
                            elapsed = max(now - started, 1)
                            speed = (downloaded - existing) / elapsed
                            if expected_size:
                                pct = downloaded / expected_size * 100
                                logging.info(
                                    "Downloaded %.2f / %.2f GB (%.1f%%), %.2f MB/s",
                                    gb(downloaded),
                                    gb(expected_size),
                                    pct,
                                    speed / 1024**2,
                                )
                            else:
                                logging.info(
                                    "Downloaded %.2f GB, %.2f MB/s",
                                    gb(downloaded),
                                    speed / 1024**2,
                                )
                            last_log = now
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and expected_size and existing == expected_size:
                logging.info("Partial file is already complete")
                break
            raise

        final_size = part.stat().st_size
        if expected_size and final_size == expected_size:
            break

        if final_size == existing:
            stalled_attempts += 1
        else:
            stalled_attempts = 0

        if stalled_attempts >= 5:
            raise RuntimeError("Download made no progress for five consecutive attempts")

        wait_seconds = min(60, 5 * attempt)
        logging.warning(
            "Connection closed before completion at %.2f GB; retrying in %s seconds",
            gb(final_size),
            wait_seconds,
        )
        time.sleep(wait_seconds)

    final_size = part.stat().st_size
    if expected_size and final_size != expected_size:
        raise RuntimeError(
            f"Downloaded size mismatch after retries: got {final_size:,} bytes, "
            f"expected {expected_size:,}"
        )

    part.replace(target)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target",
        type=Path,
        default=Path("data/raw/nasdaq_exteral_data.csv"),
    )
    parser.add_argument("--log", type=Path, default=Path("logs/fnspid_download.log"))
    parser.add_argument("--sha256", action="store_true")
    args = parser.parse_args()

    configure_logging(args.log)
    args.target.parent.mkdir(parents=True, exist_ok=True)

    if args.target.exists():
        logging.info("Target already exists: %s", args.target.resolve())
        logging.info("Existing size: %.2f GB", gb(args.target.stat().st_size))
        return 0

    url = hf_hub_url(repo_id=REPO_ID, filename=FILENAME, repo_type=REPO_TYPE)
    logging.info("Repo: %s", REPO_ID)
    logging.info("File: %s", FILENAME)
    logging.info("Target: %s", args.target.resolve())

    size = remote_size(url)
    estimate = int(EXPECTED_SIZE_GB * 1024**3)
    required = size or estimate
    free = free_bytes(args.target.parent)
    logging.info("Remote size: %s", f"{gb(size):.2f} GB" if size else "unknown")
    logging.info("D: free before download: %.2f GB", gb(free))
    logging.info("Estimated remaining after download: %.2f GB", gb(free - required))

    reserve = 8 * 1024**3
    if free - required < reserve:
        raise RuntimeError(
            "Not enough safety reserve for download. "
            f"Free={gb(free):.2f} GB, required={gb(required):.2f} GB, "
            f"reserve={gb(reserve):.2f} GB."
        )

    download(url, args.target, size)
    logging.info("Download complete: %s", args.target.resolve())
    logging.info("Final size: %.2f GB", gb(args.target.stat().st_size))
    logging.info("D: free after download: %.2f GB", gb(free_bytes(args.target.parent)))

    if args.sha256:
        logging.info("SHA256: %s", sha256_file(args.target))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
