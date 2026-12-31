"""Download free Sketchfab models or LLScenes environments.

Run from any directory with ``python pipeline/download_models/download.py``.
Credentials are read from SKETCHFAB_API_TOKEN and HF_TOKEN (or
HUGGINGFACE_HUB_TOKEN).
"""

from __future__ import annotations

import json
import os
import re
import zipfile
from pathlib import Path
from urllib.parse import quote

import requests


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "pipeline" / "assets"
SKETCHFAB_API = "https://api.sketchfab.com/v3"
HF_DATASET = "lllab/LLScenes"
HF_DATASET_FILES = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main"


def load_dotenv() -> None:
    """Load key=value entries without printing or overwriting shell variables."""
    env_file = ROOT / ".env"
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


def safe_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return name[:80] or "asset"


def unique_destination(root: Path, name: str, suffix: str) -> Path:
    """Return a destination that won't replace an existing non-empty folder."""
    stem = safe_name(name)
    destination = root / stem
    if not destination.exists() or (
        destination.is_dir() and not any(destination.iterdir())
    ):
        return destination

    stem = f"{stem}_{safe_name(suffix)}"
    destination = root / stem
    counter = 2
    while destination.exists() and (
        not destination.is_dir() or any(destination.iterdir())
    ):
        destination = root / f"{stem}_{counter}"
        counter += 1
    return destination


def hf_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def get_llscenes_index(token: str) -> list[dict]:
    """Fetch LLScenes metadata. Access must already be approved on Hugging Face."""
    response = requests.get(
        f"{HF_DATASET_FILES}/scenes.jsonl",
        headers=hf_headers(token),
        timeout=60,
    )
    if response.status_code in {401, 403}:
        raise RuntimeError(
            "Hugging Face denied access to LLScenes. Request/accept access at "
            "https://huggingface.co/datasets/lllab/LLScenes, then set HF_TOKEN "
            "to a token from the approved account."
        )
    response.raise_for_status()
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def download_llscene_model(scene: dict, token: str, destination: Path) -> Path:
    scene_path = scene.get("path")
    if not isinstance(scene_path, str) or not scene_path.strip():
        raise RuntimeError("This LLScenes index row has no usable 'path' field.")
    filename = "model.glb"
    file_path = f"{scene_path.strip().strip('/')}/{filename}"
    url = f"{HF_DATASET_FILES}/{quote(file_path, safe='/')}"
    response = requests.get(
        url,
        headers=hf_headers(token),
        stream=True,
        timeout=(30, 180),
    )
    if response.status_code in {401, 403}:
        raise RuntimeError(
            "Hugging Face denied this scene download. Confirm your account has "
            "accepted the LLScenes dataset conditions."
        )
    response.raise_for_status()
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / filename
    with output.open("wb") as file:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                file.write(chunk)
    return output


def download_llscenes(token: str) -> int:
    rows = get_llscenes_index(token)
    print("LLScenes collections:")
    print("  1. Outdoor DL3DV")
    print("  2. Indoor ScanNet++")
    print("  3. All scenes")
    collection = input("Collection [1/2/3]: ").strip().lower()
    collection_map = {"1": "DL3DV", "2": "ScanNet++", "3": "all"}
    if collection not in collection_map:
        print("Choose 1 for DL3DV, 2 for ScanNet++, or 3 for all scenes.")
        return 2
    selected_dataset = collection_map[collection]
    query = input("Optional scene ID filter (blank lists scenes): ").strip().lower()
    matches = []
    for row in rows:
        scene_id = str(row.get("scene_id", "")).lower()
        dataset = str(row.get("dataset", ""))
        dataset_matches = selected_dataset == "all" or dataset == selected_dataset
        id_matches = not query or query in scene_id
        if dataset_matches and id_matches:
            matches.append(row)
    if not matches:
        print("No scenes matched that ID filter.")
        print(
            "The index has scene IDs and dataset groups, but no city/country names "
            "such as 'America'."
        )
        print("Run again with a blank ID filter to browse the selected collection.")
        return 1
    matches = matches[:30]
    print("\nLLScenes results (review the dataset's research license before use):")
    for index, row in enumerate(matches, 1):
        label = row.get("scene_id") or row.get("path") or "scene"
        print(f"{index:2}. {row.get('dataset', 'unknown')} - {label}")
    choice = input("Number to download (Enter to cancel): ").strip()
    if not choice:
        print("Cancelled.")
        return 0
    try:
        selected_index = int(choice)
    except ValueError:
        print("That result number is not valid.")
        return 2
    if not 1 <= selected_index <= len(matches):
        print("That result number is not valid.")
        return 2
    scene = matches[selected_index - 1]
    scene_path = scene.get("path")
    if not isinstance(scene_path, str) or not scene_path.strip():
        print("That index row has no scene path, so it cannot be downloaded.")
        return 1
    label = (
        scene.get("name")
        or scene.get("scene_id")
        or scene.get("id")
        or Path(scene_path).name
    )
    folder = unique_destination(
        ASSETS / "3D_ENVIRONMENTS",
        str(label),
        scene_path.rsplit("/", 1)[-1],
    )
    try:
        download_llscene_model(scene, token, folder)
        metadata = {
            "source": "Hugging Face LLScenes",
            "dataset": f"https://huggingface.co/datasets/{HF_DATASET}",
            "license": "LLLab Research License 1.0",
            "scene": scene,
            "downloaded_file": "model.obj (converted from model.glb)",
        }
        (folder / "llscenes_attribution.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        model_path = convert_gltf_to_obj(folder)
    except (requests.RequestException, RuntimeError, OSError, ValueError) as error:
        print(f"LLScenes download failed: {error}")
        return 1
    print(f"\nSaved converted LLScenes OBJ: {model_path}")
    print("Attribution and dataset details are in llscenes_attribution.json.")
    return 0


def search_sketchfab(query: str, token: str) -> list[dict]:
    response = requests.get(
        f"{SKETCHFAB_API}/search",
        headers={"Authorization": f"Token {token}"},
        params={
            "type": "models",
            "q": query,
            "downloadable": "true",
            "sort_by": "relevance",
            "count": 24,
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    raw_results = payload.get("results") or []
    if isinstance(raw_results, dict):
        raw_results = raw_results.get("models", [])

    query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    results = []
    for item in raw_results:
        # The API filter is primary; this check excludes any non-downloadable
        # entries returned despite the filter.
        if not item.get("isDownloadable", False):
            continue
        tag_names = [
            tag if isinstance(tag, str) else tag.get("name", "")
            for tag in (item.get("tags") or [])
        ]
        searchable = " ".join(
            [str(item.get("name", "")), *map(str, tag_names)]
        ).lower()
        searchable_terms = set(re.findall(r"[a-z0-9]+", searchable))
        if query_terms and not query_terms.issubset(searchable_terms):
            continue
        user = item.get("user") or {}
        license_info = item.get("license") or {}
        results.append(
            {
                "uid": item.get("uid", ""),
                "name": item.get("name") or "Untitled",
                "author": user.get("displayName", user.get("username", "Unknown")),
                "license": license_info.get(
                    "label", license_info.get("name", "See model page")
                ),
                "url": item.get("viewerUrl", ""),
            }
        )
    return results


def download_asset(uid: str, token: str, destination: Path) -> Path:
    response = requests.get(
        f"{SKETCHFAB_API}/models/{uid}/download",
        headers={"Authorization": f"Token {token}"},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    # Sketchfab returns short-lived signed URLs; use them immediately.
    archive_url = payload.get("gltf", {}).get("url")
    if not archive_url:
        raise RuntimeError(
            "Sketchfab did not provide a downloadable glTF archive for this model."
        )
    archive_response = requests.get(archive_url, timeout=180)
    archive_response.raise_for_status()
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "asset.zip"
    archive.write_bytes(archive_response.content)
    with zipfile.ZipFile(archive) as zipped:
        root = destination.resolve()
        for member in zipped.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(
                    "Unsafe path found in downloaded archive; refusing extraction."
                )
        zipped.extractall(destination)
    archive.unlink()
    return destination


def convert_gltf_to_obj(folder: Path) -> Path:
    """Convert the downloaded glTF scene to OBJ with trimesh."""
    sources = sorted(folder.rglob("*.gltf")) + sorted(folder.rglob("*.glb"))
    if not sources:
        raise RuntimeError("The downloaded archive did not contain a .gltf or .glb file.")
    source = sources[0]
    try:
        import trimesh
    except ImportError as error:
        raise RuntimeError(
            "trimesh is required for GLTF-to-OBJ conversion. Install it with: "
            "python -m pip install trimesh"
        ) from error

    output = folder / "model.obj"
    scene = trimesh.load(str(source), force="scene")
    if not isinstance(scene, trimesh.Scene) or not scene.geometry:
        raise RuntimeError(
            f"No mesh geometry could be loaded from {source.name}."
        )
    scene.export(file_obj=str(output), file_type="obj")
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(
            f"trimesh did not create a usable OBJ file from {source.name}."
        )

    # Keep OBJ and any companion MTL/texture files; discard downloaded glTF files.
    keep = {".obj", ".mtl", ".png", ".jpg", ".jpeg", ".tga", ".bmp", ".webp"}
    for path in list(folder.rglob("*")):
        metadata_file = path.name in {
            "sketchfab_attribution.json",
            "llscenes_attribution.json",
        }
        if path.is_file() and not metadata_file and path.suffix.lower() not in keep:
            path.unlink()
    for path in sorted(folder.rglob("*"), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    return output


def record_metadata(folder: Path, item: dict, query: str) -> None:
    metadata = {
        "source": "Sketchfab",
        "source_url": item["url"],
        "uid": item["uid"],
        "title": item["name"],
        "author": item["author"],
        "license": item["license"],
        "search_query": query,
        "asset_type": "model",
    }
    (folder / "sketchfab_attribution.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> int:
    load_dotenv()
    print("Choose an asset source:")
    print("  1. Free-to-download model from Sketchfab")
    print("  2. Environment scene from LLScenes on Hugging Face")
    source = input("Source [1/2]: ").strip().lower()
    if source in {"2", "llscenes", "huggingface", "hf"}:
        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
        if not token:
            print("Set HF_TOKEN in the repository-root .env or your shell.")
            print("You must also have accepted the LLScenes access conditions on Hugging Face.")
            return 2
        try:
            return download_llscenes(token)
        except (requests.RequestException, RuntimeError, OSError, ValueError) as error:
            print(f"LLScenes lookup failed: {error}")
            return 1
    if source not in {"1", "sketchfab", "sf"}:
        print("Choose 1 for Sketchfab or 2 for LLScenes.")
        return 2

    token = os.getenv("SKETCHFAB_API_TOKEN") or os.getenv("SKETCHFAB_ACCESS_TOKEN")
    if not token:
        print("Set SKETCHFAB_API_TOKEN in .env or your shell before running this script.")
        print("Sketchfab requires an authorized API token.")
        return 2

    print("Search Sketchfab for free-to-download 3D models.")
    labels = input("Model/search label (e.g. car, person, dog): ").strip()
    query = labels or "car"
    destination_root = ASSETS / "3D_MODELS"
    try:
        items = search_sketchfab(query, token)
    except requests.RequestException as error:
        print(f"Sketchfab search failed: {error}")
        if isinstance(error, requests.HTTPError) and error.response is not None:
            print(f"HTTP {error.response.status_code}: {error.response.text[:400]}")
        return 1
    if not items:
        print("No downloadable models matched that query. Try a broader search term.")
        return 1

    print("\nFree-to-download results (check each license before reuse):")
    for index, item in enumerate(items, 1):
        print(
            f"{index:2}. {item['name']} - {item['author']} "
            f"[{item['license']}]\n    {item['url']}"
        )
    choice = input("Number to download (Enter to cancel): ").strip()
    if not choice:
        print("Cancelled.")
        return 0
    try:
        selected_index = int(choice)
    except ValueError:
        print("That result number is not valid.")
        return 2
    if not 1 <= selected_index <= len(items):
        print("That result number is not valid.")
        return 2
    item = items[selected_index - 1]

    folder = unique_destination(destination_root, item["name"], item["uid"][:8])
    try:
        download_asset(item["uid"], token, folder)
        record_metadata(folder, item, query)
        obj_path = convert_gltf_to_obj(folder)
    except (requests.RequestException, zipfile.BadZipFile, RuntimeError, OSError) as error:
        print(f"Download failed: {error}")
        return 1

    print(f"\nSaved converted OBJ: {obj_path}")
    print("Attribution and license details are in sketchfab_attribution.json.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

