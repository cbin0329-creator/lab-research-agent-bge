from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
demo_dir = ROOT / "data" / "raw" / "demo_lfc_yolo"
demo_dir.mkdir(parents=True, exist_ok=True)

(demo_dir / "metadata.json").write_text(json.dumps({"paper_id": "demo_lfc_yolo", "title": "LFC-YOLO Demo Notes", "year": 2026}, ensure_ascii=False, indent=2), encoding="utf-8")

(demo_dir / "notes.md").write_text("""
# LFC-YOLO Demo Notes

LFC-YOLO is a lightweight detector for small object detection in UAV imagery.

The method includes three main components:
1. TSD-Arch removes deep redundant computation and reconstructs a shallow high-resolution feature pyramid.
2. C2f-FCM enhances semantic and spatial complementary information.
3. GSConv reduces the computation cost in the neck.

On VisDrone2019, LFC-YOLO improves mAP50 compared with YOLOv8s and reduces parameters to about 2.9M.
""".strip(), encoding="utf-8")

print(f"Demo data created in: {demo_dir}")
