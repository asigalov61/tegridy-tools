"""Verified, lazy SoundFont bootstrap. Run directly to prefetch before serving."""

from __future__ import annotations

import hashlib
import logging
import os
from functools import lru_cache
from pathlib import Path

from tqdm import tqdm

logger = logging.getLogger("karaoke.soundfont")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
REPO = "projectlosangeles/soundfonts4u"
FILENAME = "SGM-v2.01-YamahaGrand-Guit-Bass-v2.7.sf2"
REVISION = "0686f54f943f1a0e3491a891dd31594602b67db5"
SHA256 = "cd41a4639c9e7a96413b4b22540d48e6741e24bcdabcb2eff22cd65929df3cfa"


@lru_cache(maxsize=1)
def get_soundfont() -> Path:
    """Use SF2_PATH when configured, otherwise retrieve the pinned Hugging Face file."""
    local = os.getenv("SF2_PATH")
    if local:
        path = Path(local).expanduser().resolve(strict=True)
    else:
        from huggingface_hub import hf_hub_download

        logger.info("Checking Hugging Face cache for %s", FILENAME)
        path = Path(
            hf_hub_download(repo_id=REPO, repo_type="dataset", filename=FILENAME, revision=REVISION)
        )
    with path.open("rb") as f:
        header = f.read(12)
        if header[:4] != b"RIFF" or header[8:] != b"sfbk":
            raise ValueError("Expected a binary SoundFont, not an HTML page or LFS pointer.")
        if not local:
            f.seek(0)
            digest = hashlib.sha256()
            with tqdm(
                total=path.stat().st_size,
                unit="B",
                unit_scale=True,
                desc="Verifying SF2",
                disable=None,
            ) as bar:
                for buf in iter(lambda: f.read(2**20), b""):
                    digest.update(buf)
                    bar.update(len(buf))
            if digest.hexdigest() != SHA256:
                raise ValueError("Incorrect SoundFont SHA-256. Clear the corrupted HF cache entry.")
    logger.info("SoundFont ready | %.1f MiB | %s", path.stat().st_size / 2**20, path)
    return path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(get_soundfont())
