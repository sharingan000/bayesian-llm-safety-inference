#!/usr/bin/env python3
"""Download a pinned Hugging Face snapshot when an endpoint does not support HEAD."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from huggingface_hub import HfApi, get_token


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_id")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument(
        "--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    )
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--retries", type=int, default=4)
    return parser.parse_args()


def safe_destination(local_dir: Path, relative_name: str) -> Path:
    destination = (local_dir / relative_name).resolve()
    local_root = local_dir.resolve()
    if destination != local_root and local_root not in destination.parents:
        raise ValueError(f"Unsafe repository path: {relative_name}")
    return destination


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(
    *,
    endpoint: str,
    repo_id: str,
    revision: str,
    relative_name: str,
    expected_size: int,
    expected_sha256: str | None,
    local_dir: Path,
    token: str | None,
    retries: int,
) -> dict[str, Any]:
    destination = safe_destination(local_dir, relative_name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = safe_destination(local_dir, f".downloads/{relative_name}.part")
    partial.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size == expected_size:
        if expected_sha256 is None or sha256_file(destination) == expected_sha256:
            return {"file": relative_name, "bytes": expected_size, "status": "already_valid"}

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    url = f"{endpoint.rstrip('/')}/{repo_id}/resolve/{revision}/{quote(relative_name, safe='/')}"
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        request_headers = dict(headers)
        if offset:
            request_headers["Range"] = f"bytes={offset}-"
        try:
            timeout = httpx.Timeout(connect=30, read=180, write=180, pool=30)
            with httpx.Client(follow_redirects=True, timeout=timeout) as client:
                with client.stream("GET", url, headers=request_headers) as response:
                    if response.status_code in {401, 403}:
                        raise PermissionError(
                            f"Access denied for {repo_id}/{relative_name}: HTTP "
                            f"{response.status_code}"
                        )
                    response.raise_for_status()
                    append = offset > 0 and response.status_code == 206
                    mode = "ab" if append else "wb"
                    if not append:
                        offset = 0
                    print(
                        json.dumps(
                            {
                                "attempt": attempt,
                                "file": relative_name,
                                "resume_bytes": offset,
                                "status": "downloading",
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                    with partial.open(mode) as handle:
                        for chunk in response.iter_bytes(chunk_size=8 * 1024 * 1024):
                            handle.write(chunk)
            actual_size = partial.stat().st_size
            if actual_size != expected_size:
                raise OSError(
                    f"Size mismatch for {relative_name}: expected {expected_size}, "
                    f"received {actual_size}"
                )
            if expected_sha256 is not None:
                actual_sha256 = sha256_file(partial)
                if actual_sha256 != expected_sha256:
                    raise OSError(
                        f"SHA-256 mismatch for {relative_name}: expected "
                        f"{expected_sha256}, received {actual_sha256}"
                    )
            os.replace(partial, destination)
            return {"file": relative_name, "bytes": expected_size, "status": "downloaded"}
        except PermissionError:
            raise
        except (httpx.HTTPError, OSError) as exc:
            last_error = exc
            if attempt == retries:
                break
            time.sleep(min(2**attempt, 15))
    raise RuntimeError(f"Download failed for {relative_name}: {last_error}")


def main() -> None:
    args = parse_args()
    if args.max_workers < 1 or args.retries < 1:
        raise ValueError("max-workers and retries must be positive")
    api = HfApi(endpoint=args.endpoint)
    info = api.model_info(args.repo_id, revision=args.revision, files_metadata=True)
    if info.sha != args.revision:
        raise ValueError(f"Resolved revision {info.sha} does not match requested {args.revision}")

    files = []
    for sibling in info.siblings or []:
        if any(fnmatch.fnmatch(sibling.rfilename, pattern) for pattern in args.exclude):
            continue
        if sibling.size is None:
            raise ValueError(f"Missing file size for {sibling.rfilename}")
        files.append(
            {
                "relative_name": sibling.rfilename,
                "expected_size": sibling.size,
                "expected_sha256": sibling.lfs.sha256 if sibling.lfs else None,
            }
        )
    if not files:
        raise ValueError("The selected snapshot contains no downloadable files")

    args.local_dir.mkdir(parents=True, exist_ok=True)
    token = get_token()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(
                download_file,
                endpoint=args.endpoint,
                repo_id=args.repo_id,
                revision=args.revision,
                local_dir=args.local_dir,
                token=token,
                retries=args.retries,
                **file,
            ): file["relative_name"]
            for file in files
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)

    summary = {
        "repo_id": args.repo_id,
        "revision": args.revision,
        "local_dir": str(args.local_dir),
        "file_count": len(results),
        "total_bytes": sum(result["bytes"] for result in results),
        "status": "completed",
    }
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
