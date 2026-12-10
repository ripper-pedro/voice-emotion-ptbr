"""Download Portuguese speech emotion corpora: emoUERJ (PT-BR) & EmoProsodyPort (PT-PT)."""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import requests
from tqdm import tqdm

from voice_emotion.config import EMOPROSODYPORT_DIR, EMOUERJ_DIR
from voice_emotion.data.datasets import scan_emoprosodyport, scan_emouerj

ZENODO_EMOUERJ_API = "https://zenodo.org/api/records/5427549"
PORTULAN_EMOPROSODY_URL = (
    "https://portulanclarin.net/repository/download/"
    "994c2a9ab70711ea8dc202420a000403ae73f66c224b46419406f34218bb76e9/"
)


def _download_file(url: str, dest: Path, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 128):
                if chunk:
                    f.write(chunk)
    shutil.move(str(tmp), str(dest))
    return dest


def download_emouerj(dest_dir: Path = EMOUERJ_DIR, force: bool = False) -> int:
    """Download emoUERJ (377 PT-BR .wav clips, 8 actors) from Zenodo 5427549."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = scan_emouerj(dest_dir)
    if len(existing) >= 370 and not force:
        print(f"[emoUERJ] Already present ({len(existing)} clips, {existing['speaker_id'].nunique()} speakers).")
        return len(existing)

    print(f"[emoUERJ] Fetching Zenodo record metadata: {ZENODO_EMOUERJ_API}")
    resp = requests.get(ZENODO_EMOUERJ_API, timeout=30)
    resp.raise_for_status()
    files = resp.json().get("files", [])
    if not files:
        raise RuntimeError("Zenodo record 5427549 returned no files.")

    archive_files = [f for f in files if f["key"].lower().endswith(".zip")]
    wav_files = [f for f in files if f["key"].lower().endswith(".wav")]

    if archive_files:
        for item in archive_files:
            archive_path = dest_dir / item["key"]
            print(f"[emoUERJ] Downloading {item['key']} ({item.get('size', 0) / 1e6:.1f} MB)...")
            _download_file(item["links"]["self"], archive_path, timeout=180)
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(dest_dir)
            archive_path.unlink(missing_ok=True)
    elif wav_files:
        to_fetch = [
            (item["links"]["self"], dest_dir / Path(item["key"]).name)
            for item in wav_files
            if force or not (dest_dir / Path(item["key"]).name).exists()
        ]
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = {pool.submit(_download_file, url, target): target.name for url, target in to_fetch}
            for fut in tqdm(as_completed(futures), total=len(futures), desc="emoUERJ"):
                fut.result()

    df = scan_emouerj(dest_dir)
    print(f"[emoUERJ] Ready: {len(df)} clips | {df['speaker_id'].nunique()} speakers")
    return len(df)


def download_emoprosodyport(dest_dir: Path = EMOPROSODYPORT_DIR, force: bool = False) -> int:
    """Download EmoProsodyPort (European Portuguese, CC-BY-NC-ND) from PORTULAN CLARIN."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = scan_emoprosodyport(dest_dir)
    if len(existing) >= 220 and not force:
        print(f"[EmoProsodyPort] Already present ({len(existing)} shared-emotion clips).")
        return len(existing)

    print("[EmoProsodyPort] Fetching CC-BY-NC-ND license page from PORTULAN CLARIN...")
    session = requests.Session()
    page = session.get(PORTULAN_EMOPROSODY_URL, timeout=30)
    page.raise_for_status()

    csrf_match = re.search(r"name=['\"]csrfmiddlewaretoken['\"]\s+value=['\"]([^'\"]+)['\"]", page.text)
    if not csrf_match:
        raise RuntimeError("Could not find CSRF token on PORTULAN CLARIN license page.")

    payload = {
        "csrfmiddlewaretoken": csrf_match.group(1),
        "in_licence_agree_form": "True",
        "licence": "CC-BY-NC-ND",
        "licence_agree": "on",
    }
    resp = session.post(
        PORTULAN_EMOPROSODY_URL,
        data=payload,
        headers={"Referer": PORTULAN_EMOPROSODY_URL},
        stream=True,
        timeout=180,
    )
    resp.raise_for_status()
    if "text/html" in resp.headers.get("Content-Type", "").lower():
        raise RuntimeError("Expected archive download from PORTULAN CLARIN, received HTML.")

    archive_path = dest_dir / "EmoProsodyPort.zip"
    tmp = archive_path.with_suffix(".zip.part")
    with open(tmp, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 128):
            if chunk:
                f.write(chunk)
    shutil.move(str(tmp), str(archive_path))

    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(dest_dir)
    archive_path.unlink(missing_ok=True)

    for nested in list(dest_dir.rglob("*.zip")):
        if zipfile.is_zipfile(nested):
            with zipfile.ZipFile(nested, "r") as zf:
                zf.extractall(nested.parent / nested.stem)
            nested.unlink(missing_ok=True)

    df = scan_emoprosodyport(dest_dir)
    print(f"[EmoProsodyPort] Ready: {len(df)} shared-emotion clips (PT-PT)")
    return len(df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download emoUERJ (PT-BR) and EmoProsodyPort (PT-PT).")
    parser.add_argument("--force", action="store_true", help="Re-download corpora.")
    args = parser.parse_args()

    n_br = download_emouerj(force=args.force)
    n_pt = download_emoprosodyport(force=args.force)
    print(f"\nSummary -> emoUERJ (PT-BR): {n_br} clips | EmoProsodyPort (PT-PT): {n_pt} shared-emotion clips")


if __name__ == "__main__":
    main()
