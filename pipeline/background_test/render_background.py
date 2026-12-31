"""Render one textured OBJ environment without a foreground model."""

from pathlib import Path
import sys

import mitsuba as mi
import numpy as np
from PIL import Image

PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import config
from renderer import build_scene


mi.set_variant(config.MITSUBA_VARIANT)

ENVIRONMENT_NAME = "05827a87a19ed388966065429481693c6550f4abf79b442e5a98dce357fe3b14"


ENVIRONMENT_DIR = (
    PIPELINE_DIR
    / "assets"
    / "3D_ENVIRONMENTS"
    / ENVIRONMENT_NAME
)

ENVIRONMENT_OBJ = next(ENVIRONMENT_DIR.glob("*.obj"), ENVIRONMENT_DIR / f"{ENVIRONMENT_NAME}.obj")

IMAGE_SIZE = 720


def render_scene(obj_path=ENVIRONMENT_OBJ, output_image_path="render.png"):
    """Render only the supplied environment OBJ, including its MTL textures."""
    obj_path = Path(obj_path).expanduser().resolve()
    if not obj_path.is_file():
        raise FileNotFoundError(f"Environment OBJ not found: {obj_path}")

    scene = build_scene(backend="mitsuba", device="cpu", image_size=IMAGE_SIZE)
    scene._spp = 64
    scene.load_background(str(obj_path))
    camera = config.CAMERA
    scene.set_camera_orbit(
        distance=float(camera["distance"]),
        elevation=float(camera["elevation"]),
        azimuth=float(camera["azimuth"]),
        target=tuple(float(value) for value in camera["target"]),
        fov=float(camera["fov"]),
    )

    image = scene.render()
    if image is None:
        raise RuntimeError("Mitsuba did not return an image for the environment.")

    output_path = Path(output_image_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").save(output_path)
    print(f"Successfully rendered background only to {output_path}")
    return output_path


if __name__ == "__main__":
    render_scene()
