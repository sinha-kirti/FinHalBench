import os
import requests

def download_filing(url: str, dest_path: str, timeout: int = 30) -> str:
    """Download a filing from `url` and save to `dest_path`.

    Returns the path to the saved file.
    """
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    with open(dest_path, "wb") as f:
        f.write(resp.content)
    return dest_path
