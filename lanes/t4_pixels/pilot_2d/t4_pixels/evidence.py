"""Save raw rows and honest image contact sheets for camera plumbing checks."""
import csv
import hashlib
import platform
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robokey.runlog import log_event, new_run, save_json


def begin_run(base, backend, seed=40):
    config = {"lane": "t4_pixels", "phase": "pilot_camera_plumbing", "seed": seed,
              "seeds": [seed], "synthetic": True, "training": False,
              "compute": "antioch" if backend == "isaac" else "laptop",
              "backend": backend, "machine": platform.node(), "python": sys.version,
              "numpy": np.__version__, "torch": "not imported for local camera check",
              "marker_centroid_tolerance_px": 2.0, "ik_tolerance": 0.002,
              "marker_outlier_contrast": 8, "marker_outlier_edge_margin_px": 1.5,
              "purpose": "Verify image/geometry correspondence, not learned transfer"}
    folder = Path(new_run(str(base), config=config))
    log_event(str(folder), "camera", "started", backend)
    return folder


def finish_run(folder, states, ids, fleet, images, rows, metadata):
    folder = Path(folder)
    for name, frame in images.items():
        item = fleet[name]
        np.savez_compressed(folder / f"{name}_observations.npz", rgb=frame, q=item["q"],
                            ee_base=item["robot"].to_base(item["ee_achieved"]),
                            ee_achieved=item["ee_achieved"], ee_commanded=states["ee"],
                            goal=states["goal"], hazard=states["haz"],
                            state_id=np.asarray(ids), ik_ok=item["ik_ok"])
    with (folder / "csv" / "camera_rows.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    checks = {"all_ik_valid": all(r["ik_ok"] for r in rows),
              "all_goal_visible": all(r["goal_pixels"] > 0 for r in rows),
              "all_hazard_visible": all(r["hazard_pixels"] > 0 for r in rows),
              "all_centroids_match": all(r["centroids_match"] for r in rows),
              "all_markers_localized": all(r["marker_outlier_pixels"] == 0 for r in rows),
              "all_frames_fresh": all(len({hashlib.sha256(f.tobytes()).hexdigest() for f in frames})
                                      == len(ids) for frames in images.values())}
    save_json(str(folder), "measurements", {"checks": checks, "state_ids": ids,
                                            "cameras": {n: f["robot"].camera.metadata() for n, f in fleet.items()},
                                            **metadata})
    cell, gutter, top = 256, 16, 74
    names = list(images)
    sheet = Image.new("RGB", (len(names) * (cell + gutter) + gutter,
                              len(ids) * (cell + 32) + top), (19, 23, 31))
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 14), "SYNTHETIC CAMERA CHECK - pilot 40 - no trained models", fill="white")
    draw.text((16, 34), metadata["description"], fill=(190, 198, 214))
    for col, name in enumerate(names):
        x = gutter + col * (cell + gutter)
        draw.text((x, 55), f"{name}: {fleet[name]['robot'].n} joints", fill="white")
        for row, frame in enumerate(images[name]):
            y = top + row * (cell + 32)
            sheet.paste(Image.fromarray(frame).resize((cell, cell), Image.Resampling.NEAREST), (x, y))
            draw.text((x, y + cell + 7), f"world state {row}: {ids[row][:8]}", fill=(190, 198, 214))
    sheet.save(folder / "camera_strip.png")
    for key, value in checks.items():
        log_event(str(folder), "checks", key, value)
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in folder.rglob("*") if p.is_file()}
    save_json(str(folder), "file_hashes", manifest)
    archive = folder / "camera_evidence.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p != archive:
                zipf.write(p, p.relative_to(folder))
    return checks


def make_row(folder, name, index, ids, item, measurement, backend):
    g, h = measurement["goal"], measurement["hazard"]
    return {"run": Path(folder).name, "seed": 40, "backend": backend, "robot": name,
            "state_index": index, "state_id": ids[index],
            "ik_ok": bool(item["ik_ok"][index]), "ik_error": float(item["ik_error"][index]),
            "goal_pixels": g["pixels"], "hazard_pixels": h["pixels"],
            "goal_centroid_error_px": g["error_px"], "hazard_centroid_error_px": h["error_px"],
            "marker_outlier_pixels": g["outlier_pixels"] + h["outlier_pixels"],
            "centroids_match": all(m["error_px"] is not None and m["error_px"] <= 2.0 for m in (g, h))}
