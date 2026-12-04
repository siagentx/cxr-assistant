"""Fetch 6 public-dataset, de-identified chest X-ray sample images into sample_images/.

Source:
- Primary: ieee8023/covid-chestxray-dataset (open research repository on GitHub)
- Secondary: mlmed/torchxrayvision test fixtures on GitHub
"""

from __future__ import annotations

import io
from pathlib import Path

import requests
from PIL import Image

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_images"
ALLOWED_EXTS = {".png", ".jpg", ".jpeg"}

# Curated open-dataset API endpoints (no PII, public research datasets)
GITHUB_IMAGE_SOURCES = [
    "https://api.github.com/repos/mlmed/torchxrayvision/contents/tests",
    "https://api.github.com/repos/ieee8023/covid-chestxray-dataset/contents/images",
]

TARGET_COUNT = 6


def _is_valid_image(raw_bytes: bytes) -> bool:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        return True
    except Exception:
        return False


def fetch_samples(target_count: int = TARGET_COUNT) -> list[Path]:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    seen_names: set[str] = set()

    headers = {"Accept": "application/vnd.github+json", "User-Agent": "CXR-Assist-Research-Demo"}

    for api_url in GITHUB_IMAGE_SOURCES:
        if len(saved) >= target_count:
            break
        try:
            resp = requests.get(api_url, headers=headers, timeout=20)
            resp.raise_for_status()
            entries = resp.json()
        except Exception as exc:
            print(f"[warn] Could not query {api_url}: {exc}")
            continue

        if not isinstance(entries, list):
            continue

        for entry in entries:
            if len(saved) >= target_count:
                break
            if entry.get("type") != "file":
                continue
            name = str(entry.get("name", ""))
            ext = Path(name).suffix.lower()
            if ext not in ALLOWED_EXTS:
                continue
            # Prefer moderately sized images (< 2 MB) for fast demo loading
            size_bytes = int(entry.get("size") or 0)
            if size_bytes <= 0 or size_bytes > 2_000_000:
                continue

            download_url = entry.get("download_url")
            if not download_url:
                continue

            safe_name = f"sample_{len(saved) + 1:02d}{ext}"
            if safe_name in seen_names:
                continue

            try:
                img_resp = requests.get(download_url, headers=headers, timeout=25)
                img_resp.raise_for_status()
                raw = img_resp.content
                if not _is_valid_image(raw):
                    continue
                out_path = SAMPLE_DIR / safe_name
                out_path.write_bytes(raw)
                saved.append(out_path)
                seen_names.add(safe_name)
                print(f"[ok] Saved {out_path.name} (from {name})")
            except Exception as exc:
                print(f"[warn] Failed downloading {name}: {exc}")

    return saved


if __name__ == "__main__":
    results = fetch_samples()
    print(f"Downloaded {len(results)} sample chest X-ray image(s) into {SAMPLE_DIR}.")
    if not results:
        print(
            "Automatic download failed (check network/GitHub rate limits). "
            "Please manually download 5-6 public chest X-ray PNG/JPG images from "
            "https://github.com/ieee8023/covid-chestxray-dataset/tree/master/images "
            f"and place them in {SAMPLE_DIR}."
        )
