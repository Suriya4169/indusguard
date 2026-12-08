"""End-to-end CLI demo generating a synthetic industrial defect image and running the full crew."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.agents.crew import IndustrialInspectionCrew
from src.config import DEFECT_CLASSES
from src.vision.dataset import generate_synthetic_asset_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IndusGuard-AI end-to-end inspection demo")
    parser.add_argument(
        "--defect",
        choices=DEFECT_CLASSES,
        default="corrosion",
        help="Synthetic defect type to simulate",
    )
    parser.add_argument("--asset-id", default="REFINERY-PIPE-402", help="Industrial asset tag")
    parser.add_argument(
        "--save-image",
        type=Path,
        default=Path("data/samples/demo_asset.png"),
        help="Path to save the generated inspection image",
    )
    args = parser.parse_args()

    image = generate_synthetic_asset_image(args.defect, seed=2026)
    args.save_image.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.save_image)

    crew = IndustrialInspectionCrew()
    report = crew.run_inspection(image=image, asset_id=args.asset_id)
    print(report.to_markdown())


if __name__ == "__main__":
    main()
