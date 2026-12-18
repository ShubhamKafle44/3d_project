import re
import sys
import math
from datetime import datetime
from pathlib import Path

import torch

import config
from config import DETECTOR_NAMES
from detector import create_detector
from scene_setup import  build_scene_layout
from search import (
    PROPERTIES,
    run_gradient_descent,
)
from search.artifacts import save_detection_image


def _safe_name(value):
    path = Path(value)
    label = path.stem if path.suffix.lower() == ".obj" else path.name
    return re.sub(r"[^A-Za-z0-9_-]+", "_", label).strip("_") or "asset"


def main():
    epochs = config.SEARCH["epochs"]
    learning_rate = config.SEARCH["gradient_learning_rate"]

    # Default for background process.
    detector_name = "yolo26m"

    # Other targets: "POSITION", "ROTATION", "POSE", "LIGHTING", "TEXTURE"
    property = "POSITION"

    # Allow long runs to be started with an epoch override.
    if len(sys.argv) > 1:
        i = 1
        while i < len(sys.argv):
            if sys.argv[i] == "--epochs":
                if i + 1 >= len(sys.argv):
                    raise ValueError("--epochs requires a value")
                try:
                    epochs = int(sys.argv[i + 1])
                except ValueError:
                    raise ValueError("--epochs must be a positive integer")
                i += 2
            elif sys.argv[i] == "--learning-rate":
                if i + 1 >= len(sys.argv):
                    raise ValueError("--learning-rate requires a value")
                try:
                    learning_rate = float(sys.argv[i + 1])
                except ValueError as error:
                    raise ValueError("--learning-rate must be a positive number") from error
                i += 2
            elif sys.argv[i] == "--detector":
                if i + 1 >= len(sys.argv):
                    raise ValueError("--detector requires a value")
                detector_name = sys.argv[i + 1]
                i += 2
            elif sys.argv[i] == "--property":
                if i + 1 >= len(sys.argv):
                    raise ValueError("--property requires a value")
                property = sys.argv[i + 1].upper()
                i += 2
            else:
                i += 1

    # =========================
    # SETTINGS
    # =========================

    # "pytorch3d" or "mitsuba"
    renderer = "mitsuba"


    # FOR TEXTURE searches
    texture_attack_target = "shirt"

    #DEFINE MODELS
    model = "Human"
    environment = "road"

    #CLASSIFIER
    detector_target = "person"


    success_threshold = config.SEARCH["success_threshold"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scene_image_size = config.DETECTOR_INPUT_SIZES[detector_name]

    if renderer not in {"pytorch3d", "mitsuba"}:
        raise ValueError("renderer must be 'pytorch3d' or 'mitsuba'")
    if property not in PROPERTIES:
        raise ValueError(f"property must be one of {PROPERTIES}, got {property!r}")
    if detector_name not in DETECTOR_NAMES:
        raise ValueError(
            f"detector must be one of {DETECTOR_NAMES}, got {detector_name!r}"
        )

    if epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning rate must be a positive finite number")



    output_root = Path(__file__).resolve().parent / "outputs"
    output_root.mkdir(parents=True, exist_ok=True)
    # NAME OF THE IMAGE
    run_name = (
        f"{_safe_name(model)}_{_safe_name(environment)}_"
        f"{_safe_name(detector_name)}"
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    learning_rate_label = f"{learning_rate:g}".replace(".", "p")
    out_dir = output_root / f"{timestamp}_{property}_e{epochs}_lr{learning_rate_label}_{run_name}"
    out_dir.mkdir()



    # OUTPUT FORMAT
    print("=" * 60)
    print("Adversarial Search")
    print(f"Renderer : {renderer}")
    print(f"Detector : {detector_name}")
    print(f"3D model : {model}")
    print(f"Environment: {environment}")
    print(f"Property : {property}")
    print(f"Image size: {scene_image_size}x{scene_image_size}")
    print(f"Learning rate: {learning_rate:g}")
    print("Search mode: gradient")
    print(f"Folder: {out_dir.name}")
    print("=" * 60)



   #BUILD THE SCENE WITH 3d MODEL AND THE ENVIRONMENT
    scene = build_scene_layout(
        renderer,
        device=device,
        image_size=scene_image_size,
        model=model,
        environment=environment,
    )
    #DEFINE THE CLASSIFIER
    classifier = create_detector(
        model_name=detector_name,
        target_class=detector_target,
        device=device,
    )


    # =========================
    # INITIAL RENDER
    # =========================

    initial_img = scene.render()

    if initial_img is None:
        print("ERROR: Initial render failed.")
        return

    initial_detections = classifier.classify(initial_img).get("detections", [])
    save_detection_image(
        initial_img, str(out_dir / f"{run_name}_initial_render.png"), initial_detections
    )


    # Prepare the texture attack only after saving the original baseline render.
    if renderer == "mitsuba" and property == "TEXTURE":
        scene.set_texture_attack_target(texture_attack_target)
        scene.set_texture_image(scene.load_texture_attack_image())


    # =========================
    # ADVERSARIAL SEARCH
    # =========================

    result = run_gradient_descent(
        scene,
        classifier,
        property,
        epochs=epochs,
        learning_rate=learning_rate,
        validate_every=config.SEARCH["gradient_validate_every"], 
        success_threshold=success_threshold,
        snapshot_dir=str(out_dir / "snapshots"),
        snapshot_every=config.SEARCH["gradient_snapshot_every"],
        metrics_csv=str(out_dir / "metrics.csv"),
        snapshot_prefix=f"e{epochs}_lr{learning_rate:g}_{run_name}",
    )



    # =========================
    # SAVE RESULT
    # =========================

    output_path = (
        out_dir / f"adversarial_result_{run_name}_"
        f"{renderer}_{property.lower()}.png"
    )

    best_detections = classifier.classify(result.best_image).get("detections", [])
    save_detection_image(result.best_image, str(output_path), best_detections)
    if property == "TEXTURE" and hasattr(scene, "save_texture_images"):
        texture_paths = scene.save_texture_images(
            str(out_dir / "optimized_textures"), result.best_property_value
        )
        for texture_path in texture_paths:
            print(f"Optimized texture  : {texture_path}")

    print("\nRESULT")
    print(f"Success           : {result.success}")
    print(f"Best step         : {result.best_step}")
    print(f"{classifier.target_name} probability : {result.best_prob * 100:.2f}%")
    print(f"Saved              : {output_path}")


if __name__ == "__main__":
    main()
