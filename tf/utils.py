import os
import hashlib
import urllib.request
import tempfile
from urllib.parse import urlsplit, unquote
from pathlib import Path


def download_if_url(source: str, cache_dir: str = ".tf_cache") -> str:
    """Download the source if it is a URL, otherwise return it unchanged.

    Downloads are cached by URL so the same video is not fetched twice.

    Args:
        source (str): Local path or http(s) URL to the video.
        cache_dir (str): Folder where downloaded videos are cached.

    Returns:
        str: A local file path to the video.
    """
    if not source.startswith(("http://", "https://")):
        return source

    os.makedirs(cache_dir, exist_ok=True)

    # create deterministic filename
    url_hash = hashlib.md5(source.encode()).hexdigest()
    filename = Path(unquote(urlsplit(source).path.rsplit("/", 1)[-1])).name
    filename = "".join(c if c.isascii() and (c.isalnum() or c in "._-") else "_" for c in filename)[:100]
    filename = filename.strip(".") or "video"
    local_path = Path(cache_dir) / f"{url_hash}_{filename}"

    if local_path.is_file() and local_path.stat().st_size > 0:
        return str(local_path)

    print(f"Downloading sample video from {source}...")
    # Publish the cache entry only after a complete download. A failed or
    # interrupted transfer must not be reused as a valid video on the next run.
    with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".part", delete=False) as temp:
        temporary_path = Path(temp.name)
    try:
        urllib.request.urlretrieve(source, temporary_path)
        if temporary_path.stat().st_size == 0:
            raise OSError("Downloaded video is empty")
        os.replace(temporary_path, local_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Saved to {local_path}")

    return str(local_path)
