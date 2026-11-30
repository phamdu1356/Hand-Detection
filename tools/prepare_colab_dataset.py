"""Prepare zero-leakage supplemental training bundle and OOD blocklist for Colab Pro (hand_pose_v4).

Builds a self-contained zip (`hand_pose_v4_extra_train.zip`) ready to upload to Google Drive
(`MyDrive/Hand_Drone_Models/`), containing ONLY train-safe local assets:
  1. CMU Panoptic HandDB `manual_train` (998 unique scenes / 1,910 multi-angle real hands,
     grouped by image SHA-256; strictly excludes `manual_test`).
  2. Local `hand-keypoints-10m_aug` (`aug_pos` far-field small hands + `aug_neg` empty-label negatives).
  3. `manifest_v4_extra.json` with per-file tags (`cmu_train`, `cmu_ok`, `cmu_one`, `aug_pos`, `aug_neg`)
     so Colab can oversample rare classes (`ok`, `one`, full-scene CMU) cleanly via `train_v4.txt`
     without duplicating image bytes.
  4. `ood_test_blocklist.json` containing SHA-256 hashes of ALL 4 locked OOD test benchmarks
     (`FreiHAND Eval`, `CMU manual_test`, `COCO-WholeBody val2017`, `HaGRID Test`) + `hand-keypoints/val`
     + HaGRID test UUIDs, so Colab enforces the same hard zero-leakage check on every dataset it downloads.

Usage:
  .venv/bin/python -m tools.prepare_colab_dataset
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from benchmark.ood_metrics import derive_box_from_kps
from benchmark.schema import file_sha256
from dronectl.hand_rules import analyze_hand_keypoints
from tools.eval_tier1_static import HAND_CONNECTIONS, _collect_images

REPO_ROOT = Path(__file__).resolve().parent.parent

_FINGER_COLORS: dict[int, tuple[int, int, int]] = {
    0: (255, 255, 255),  # wrist = white
    1: (0, 0, 255), 2: (0, 0, 255), 3: (0, 0, 255), 4: (0, 0, 255),            # thumb = red
    5: (0, 255, 255), 6: (0, 255, 255), 7: (0, 255, 255), 8: (0, 255, 255),    # index = yellow
    9: (0, 255, 0), 10: (0, 255, 0), 11: (0, 255, 0), 12: (0, 255, 0),         # middle = green
    13: (255, 255, 0), 14: (255, 255, 0), 15: (255, 255, 0), 16: (255, 255, 0),# ring = cyan
    17: (255, 0, 255), 18: (255, 0, 255), 19: (255, 0, 255), 20: (255, 0, 255),# pinky = magenta
}


def format_yolo_pose_line(
    box_xyxy: tuple[float, float, float, float],
    kps_xy: np.ndarray,
    vis: np.ndarray,
    width: int,
    height: int,
    *,
    min_box_px: float = 2.0,
    min_in_frame_kpts: int = 5,
) -> str | None:
    """Format one 21-keypoint hand instance into a normalized Ultralytics YOLO-pose label line."""
    if width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    x1 = float(np.clip(x1, 0.0, float(width)))
    y1 = float(np.clip(y1, 0.0, float(height)))
    x2 = float(np.clip(x2, 0.0, float(width)))
    y2 = float(np.clip(y2, 0.0, float(height)))
    bw = x2 - x1
    bh = y2 - y1
    if bw < min_box_px or bh < min_box_px:
        return None

    kps = np.asarray(kps_xy, dtype=np.float64).reshape(21, 2)
    vis_arr = np.asarray(vis, dtype=bool).reshape(21)

    kp_tokens: list[str] = []
    in_frame = 0
    for k in range(21):
        xk, yk = float(kps[k, 0]), float(kps[k, 1])
        ok = (
            bool(vis_arr[k])
            and np.isfinite(xk)
            and np.isfinite(yk)
            and 0.0 <= xk <= float(width)
            and 0.0 <= yk <= float(height)
        )
        if ok:
            in_frame += 1
            xn = float(np.clip(xk / float(width), 0.0, 1.0))
            yn = float(np.clip(yk / float(height), 0.0, 1.0))
            kp_tokens.append(f"{xn:.6f} {yn:.6f} 2")
        else:
            kp_tokens.append("0.000000 0.000000 0")

    if in_frame < min_in_frame_kpts:
        return None

    cx = float(np.clip((x1 + x2) * 0.5 / float(width), 0.0, 1.0))
    cy = float(np.clip((y1 + y2) * 0.5 / float(height), 0.0, 1.0))
    wn = float(np.clip(bw / float(width), 0.0, 1.0))
    hn = float(np.clip(bh / float(height), 0.0, 1.0))
    return f"0 {cx:.6f} {cy:.6f} {wn:.6f} {hn:.6f} " + " ".join(kp_tokens)


_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _collect_images_recursive(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _IMG_EXTS)


def _hash_dir(root: Path | None) -> list[str]:
    if root is None or not root.is_dir():
        return []
    return sorted({file_sha256(p) for p in _collect_images_recursive(root)})


def _find_subdir(root: Path | None, name: str) -> Path | None:
    if root is None or not root.is_dir():
        return None
    if root.name == name:
        return root
    hits = sorted(p for p in root.rglob(name) if p.is_dir())
    return hits[0] if hits else None


def build_ood_test_blocklist(
    *,
    freihand_eval_dir: Path | None = None,
    cmu_dir: Path | None = None,
    coco_val_dir: Path | None = None,
    hagrid_test_dir: Path | None = None,
    hk_val_dir: Path | None = None,
) -> dict[str, Any]:
    """Collect SHA-256 hashes of all locked OOD test datasets + hand-keypoints/val."""
    cmu_test_dir = _find_subdir(cmu_dir, "manual_test")
    fh_shas = _hash_dir(freihand_eval_dir)
    cmu_test_shas = _hash_dir(cmu_test_dir)
    coco_shas = _hash_dir(coco_val_dir)
    hagrid_shas = _hash_dir(hagrid_test_dir)
    val_shas = _hash_dir(hk_val_dir)

    hagrid_uuids: list[str] = []
    if hagrid_test_dir is not None and hagrid_test_dir.is_dir():
        hagrid_uuids = sorted({p.stem for p in _collect_images_recursive(hagrid_test_dir)})

    ood_all = sorted(set(fh_shas) | set(cmu_test_shas) | set(coco_shas) | set(hagrid_shas))
    return {
        "counts": {
            "freihand_eval": len(fh_shas),
            "cmu_manual_test": len(cmu_test_shas),
            "coco_val2017": len(coco_shas),
            "hagrid_test": len(hagrid_shas),
            "ood_test_unique_total": len(ood_all),
            "hand_keypoints_val": len(val_shas),
            "hagrid_test_uuids": len(hagrid_uuids),
        },
        "ood_test_sha256": ood_all,
        "hand_keypoints_val_sha256": val_shas,
        "hagrid_test_uuids": hagrid_uuids,
    }


def _resolve_cmu_img_for_json(jp: Path) -> Path | None:
    cand = jp.with_suffix(".jpg")
    if cand.exists():
        return cand
    stem = jp.stem
    for suf in ("_l", "_r", "_left", "_right"):
        if stem.endswith(suf):
            c2 = jp.with_name(stem[: -len(suf)] + ".jpg")
            if c2.exists():
                return c2
    return None


def convert_cmu_manual_train(
    cmu_root: Path,
    out_img_dir: Path,
    out_lbl_dir: Path,
    blocked_ood_shas: set[str],
    val_shas: set[str],
    *,
    strict_ood: bool = True,
) -> dict[str, Any]:
    """Convert CMU `manual_train` (only) to multi-hand YOLO 21-kpt format grouped by SHA-256."""
    tr_dir = _find_subdir(cmu_root, "manual_train")
    if tr_dir is None:
        raise FileNotFoundError(f"CMU manual_train directory not found under {cmu_root}")

    by_sha: dict[str, dict[str, Any]] = {}
    val_skipped = 0
    for jp in sorted(tr_dir.glob("*.json")):
        img_p = _resolve_cmu_img_for_json(jp)
        if img_p is None:
            continue
        sha = file_sha256(img_p)
        if sha in blocked_ood_shas:
            if strict_ood:
                raise RuntimeError(f"ZERO-LEAKAGE ABORT: CMU train image matches OOD test SHA-256: {img_p}")
            continue
        if sha in val_shas:
            val_skipped += 1
            continue
        entry = by_sha.setdefault(sha, {"img_path": img_p, "jsons": []})
        entry["jsons"].append(jp)

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    exported_files: list[str] = []
    ok_files: list[str] = []
    one_files: list[str] = []
    gesture_counts: Counter[str] = Counter()
    total_hands = 0
    dup_hands_skipped = 0

    for idx, sha in enumerate(sorted(by_sha.keys())):
        entry = by_sha[sha]
        img_p: Path = entry["img_path"]
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        H, W = img.shape[:2]

        lines: list[str] = []
        seen_keys: set[tuple[int, int, int, int]] = set()
        img_gestures: set[str] = set()

        for jp in entry["jsons"]:
            data = json.loads(jp.read_text(encoding="utf-8"))
            pts = np.asarray(data.get("hand_pts", []), dtype=np.float64)
            if pts.shape != (21, 3):
                continue
            kps_xy = pts[:, :2]
            vis = pts[:, 2] > 0.0
            if int(vis.sum()) < 5:
                continue
            wkey = (
                int(round(kps_xy[0, 0])), int(round(kps_xy[0, 1])),
                int(round(kps_xy[9, 0])), int(round(kps_xy[9, 1])),
            )
            if wkey in seen_keys:
                dup_hands_skipped += 1
                continue
            seen_keys.add(wkey)
            box = derive_box_from_kps(kps_xy, vis, W, H, pad_frac=0.15)
            if box is None:
                continue
            line = format_yolo_pose_line(box, kps_xy, vis, W, H)
            if line is None:
                continue
            lines.append(line)
            total_hands += 1
            if int(vis.sum()) >= 14:
                g, _, _ = analyze_hand_keypoints(kps_xy)
                gesture_counts[g] += 1
                img_gestures.add(g)

        if not lines:
            continue

        stem = f"cmu_tr_{idx:05d}"
        dst_img = out_img_dir / f"{stem}.jpg"
        dst_lbl = out_lbl_dir / f"{stem}.txt"
        if img_p.suffix.lower() in (".jpg", ".jpeg"):
            shutil.copy2(img_p, dst_img)
        else:
            cv2.imwrite(str(dst_img), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")

        fname = dst_img.name
        exported_files.append(fname)
        if "ok" in img_gestures:
            ok_files.append(fname)
        if "one" in img_gestures:
            one_files.append(fname)

    return {
        "n_images": len(exported_files),
        "n_hands": total_hands,
        "dup_hands_skipped": dup_hands_skipped,
        "val_shas_skipped": val_skipped,
        "gesture_counts": dict(sorted(gesture_counts.items())),
        "files": exported_files,
        "ok_files": ok_files,
        "one_files": one_files,
    }


def _parse_yolo_pose_gestures(lbl_text: str) -> list[str]:
    gestures: list[str] = []
    for raw in lbl_text.splitlines():
        parts = raw.strip().split()
        if len(parts) < 5 + 63:
            continue
        kpts = np.array([float(v) for v in parts[5:68]], dtype=np.float32).reshape(21, 3)
        if int((kpts[:, 2] > 0).sum()) >= 14:
            g, _, _ = analyze_hand_keypoints(kpts[:, :2] * 1000.0)
            gestures.append(g)
    return gestures


def package_aug_10m(
    aug_root: Path,
    out_img_dir: Path,
    out_lbl_dir: Path,
    blocked_ood_shas: set[str],
    val_shas: set[str],
    *,
    strict_ood: bool = True,
) -> dict[str, Any]:
    """Copy verified `hand-keypoints-10m_aug` (`aug_pos` + `aug_neg`) with zero-leakage gate."""
    src_img_dir = aug_root / "images" / "train"
    src_lbl_dir = aug_root / "labels" / "train"
    if not src_img_dir.is_dir():
        raise FileNotFoundError(f"aug_10m images/train not found under {aug_root}")

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    pos_files: list[str] = []
    neg_files: list[str] = []
    ok_files: list[str] = []
    val_skipped = 0
    seen_shas: set[str] = set()
    intra_dups = 0
    gesture_counts: Counter[str] = Counter()

    for img_p in _collect_images(src_img_dir):
        sha = file_sha256(img_p)
        if sha in blocked_ood_shas:
            if strict_ood:
                raise RuntimeError(f"ZERO-LEAKAGE ABORT: aug_10m image matches OOD test SHA-256: {img_p}")
            continue
        if sha in val_shas:
            val_skipped += 1
            continue
        if sha in seen_shas:
            intra_dups += 1
            continue
        seen_shas.add(sha)

        lbl_p = src_lbl_dir / f"{img_p.stem}.txt"
        lbl_text = lbl_p.read_text(encoding="utf-8") if lbl_p.is_file() else ""
        non_empty = [ln.strip() for ln in lbl_text.splitlines() if ln.strip()]

        # Validate positive YOLO pose lines; negatives stay strictly empty 0-byte .txt
        valid_lines: list[str] = []
        for ln in non_empty:
            parts = ln.split()
            if len(parts) == 5 + 63:
                valid_lines.append(" ".join(parts))
        if non_empty and not valid_lines:
            continue

        dst_img = out_img_dir / img_p.name
        dst_lbl = out_lbl_dir / f"{img_p.stem}.txt"
        shutil.copy2(img_p, dst_img)
        if valid_lines:
            dst_lbl.write_text("\n".join(valid_lines) + "\n", encoding="utf-8")
            pos_files.append(dst_img.name)
            gs = _parse_yolo_pose_gestures("\n".join(valid_lines))
            for g in gs:
                gesture_counts[g] += 1
            if "ok" in gs:
                ok_files.append(dst_img.name)
        else:
            dst_lbl.write_text("", encoding="utf-8")
            neg_files.append(dst_img.name)

    return {
        "n_pos": len(pos_files),
        "n_neg": len(neg_files),
        "val_shas_skipped": val_skipped,
        "intra_dups_skipped": intra_dups,
        "gesture_counts": dict(sorted(gesture_counts.items())),
        "pos_files": pos_files,
        "neg_files": neg_files,
        "ok_files": ok_files,
    }


def render_verify_overlays(
    img_dir: Path,
    lbl_dir: Path,
    out_dir: Path,
    filenames: list[str],
) -> list[Path]:
    """Render visual GT verification overlays (bbox + color-coded 21 kpts + rule readout)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    saved: list[Path] = []
    for idx, fname in enumerate(filenames, start=1):
        img_p = img_dir / fname
        lbl_p = lbl_dir / f"{Path(fname).stem}.txt"
        if not img_p.is_file():
            continue
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        H, W = im.shape[:2]
        lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()] if lbl_p.is_file() else []
        for ln in lines:
            parts = [float(x) for x in ln.split()]
            if len(parts) < 5 + 63:
                continue
            cx, cy, bw, bh = parts[1] * W, parts[2] * H, parts[3] * W, parts[4] * H
            x1, y1 = int(round(cx - bw / 2.0)), int(round(cy - bh / 2.0))
            x2, y2 = int(round(cx + bw / 2.0)), int(round(cy + bh / 2.0))
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 220, 0), 2)
            kpts = np.array(parts[5:68], dtype=np.float32).reshape(21, 3)
            kxy = np.column_stack([kpts[:, 0] * W, kpts[:, 1] * H])
            vis = kpts[:, 2] > 0
            for a, b in HAND_CONNECTIONS:
                if vis[a] and vis[b]:
                    cv2.line(im, (int(kxy[a, 0]), int(kxy[a, 1])), (int(kxy[b, 0]), int(kxy[b, 1])), _FINGER_COLORS[b], 2)
            for k in range(21):
                if vis[k]:
                    cv2.circle(im, (int(kxy[k, 0]), int(kxy[k, 1])), 3, _FINGER_COLORS[k], -1)
            for k, tag in ((0, "W0"), (4, "T4"), (8, "I8"), (20, "P20")):
                if vis[k]:
                    cv2.putText(im, tag, (int(kxy[k, 0]) + 3, int(kxy[k, 1]) - 3),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, _FINGER_COLORS[k], 1, cv2.LINE_AA)
            if int(vis.sum()) >= 14:
                g, _, _ = analyze_hand_keypoints(kxy)
                cv2.putText(im, g, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        tag_text = f"{fname} ({len(lines)} hands)" if lines else f"{fname} (NEGATIVE / 0 hands)"
        cv2.putText(im, tag_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        out_p = out_dir / f"{idx:02d}_{Path(fname).stem}.png"
        cv2.imwrite(str(out_p), im)
        saved.append(out_p)
    return saved


def build_extra_bundle(
    *,
    output_zip: Path,
    verify_dir: Path | None = None,
    cmu_dir: Path | None = None,
    aug_dir: Path | None = None,
    hk_dir: Path | None = None,
    freihand_eval_dir: Path | None = None,
    coco_val_dir: Path | None = None,
    hagrid_test_dir: Path | None = None,
    strict_ood: bool = True,
) -> dict[str, Any]:
    """Assemble and verify the complete zero-leakage supplemental zip for Colab Pro."""
    hk_val_dir = (hk_dir / "images" / "val") if (hk_dir is not None and (hk_dir / "images" / "val").is_dir()) else None
    blocklist = build_ood_test_blocklist(
        freihand_eval_dir=freihand_eval_dir,
        cmu_dir=cmu_dir,
        coco_val_dir=coco_val_dir,
        hagrid_test_dir=hagrid_test_dir,
        hk_val_dir=hk_val_dir,
    )
    blocked_ood_shas = set(blocklist["ood_test_sha256"])
    val_shas = set(blocklist["hand_keypoints_val_sha256"])

    with tempfile.TemporaryDirectory(prefix="hand_v4_extra_") as td:
        bundle_root = Path(td) / "hand_pose_v4_extra"
        img_dir = bundle_root / "images" / "train"
        lbl_dir = bundle_root / "labels" / "train"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        cmu_stats: dict[str, Any] | None = None
        if cmu_dir is not None and _find_subdir(cmu_dir, "manual_train") is not None:
            cmu_stats = convert_cmu_manual_train(
                cmu_dir, img_dir, lbl_dir, blocked_ood_shas, val_shas, strict_ood=strict_ood
            )

        aug_stats: dict[str, Any] | None = None
        if aug_dir is not None and (aug_dir / "images" / "train").is_dir():
            aug_stats = package_aug_10m(
                aug_dir, img_dir, lbl_dir, blocked_ood_shas, val_shas, strict_ood=strict_ood
            )

        # Final independent zero-leakage pass across EVERY staged image
        staged_imgs = _collect_images(img_dir)
        leaked_final = [str(p.name) for p in staged_imgs if file_sha256(p) in blocked_ood_shas]
        if leaked_final:
            raise RuntimeError(f"FINAL ZERO-LEAKAGE CHECK FAILED: {len(leaked_final)} leaked images: {leaked_final[:5]}")

        manifest: dict[str, Any] = {
            "bundle_name": "hand_pose_v4_extra",
            "total_staged_images": len(staged_imgs),
            "ood_test_leaks_verified": 0,
            "blocklist_counts": blocklist["counts"],
            "cmu_manual_train": {
                k: v for k, v in (cmu_stats or {}).items() if k not in ("files", "ok_files", "one_files")
            },
            "aug_10m": {
                k: v for k, v in (aug_stats or {}).items() if k not in ("pos_files", "neg_files", "ok_files")
            },
            "tags": {
                "cmu_train": (cmu_stats or {}).get("files", []),
                "cmu_ok": (cmu_stats or {}).get("ok_files", []),
                "cmu_one": (cmu_stats or {}).get("one_files", []),
                "aug_pos": (aug_stats or {}).get("pos_files", []),
                "aug_neg": (aug_stats or {}).get("neg_files", []),
                "aug_ok": (aug_stats or {}).get("ok_files", []),
            },
        }

        (bundle_root / "manifest_v4_extra.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (bundle_root / "ood_test_blocklist.json").write_text(
            json.dumps(blocklist, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Save visual GT verification samples locally if requested
        verify_paths: list[str] = []
        if verify_dir is not None:
            picks: list[str] = []
            for bucket, limit in (
                (manifest["tags"]["cmu_ok"], 2),
                (manifest["tags"]["cmu_train"], 2),
                (manifest["tags"]["aug_pos"], 1),
                (manifest["tags"]["aug_neg"], 1),
            ):
                for fn in bucket:
                    if fn not in picks:
                        picks.append(fn)
                        limit -= 1
                    if limit <= 0:
                        break
            saved = render_verify_overlays(img_dir, lbl_dir, verify_dir, picks)
            verify_paths = [str(p) for p in saved]
            (verify_dir / "manifest_v4_extra.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        output_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output_zip, "w") as zf:
            for fp in sorted(bundle_root.rglob("*")):
                if not fp.is_file():
                    continue
                arcname = str(fp.relative_to(bundle_root.parent))
                comp = zipfile.ZIP_STORED if fp.suffix.lower() in (".jpg", ".jpeg", ".png") else zipfile.ZIP_DEFLATED
                zf.write(fp, arcname=arcname, compress_type=comp)

    manifest["output_zip"] = str(output_zip.resolve())
    manifest["output_zip_mb"] = round(output_zip.stat().st_size / (1024 * 1024), 2)
    manifest["verify_overlays"] = verify_paths
    return manifest


def main(argv: list[str] | None = None) -> int:
    datasets_root = REPO_ROOT.parent / "datasets"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cmu-dir", type=Path, default=datasets_root / "ood_bench" / "cmu_handdb" / "extracted")
    ap.add_argument(
        "--include-aug-10m",
        action="store_true",
        help="also package synthetic hand-keypoints-10m_aug (OFF by default: real COCO backgrounds in Colab replace cartoon blocks)",
    )
    ap.add_argument("--aug-dir", type=Path, default=datasets_root / "hand-keypoints-10m_aug")
    ap.add_argument("--hk-dir", type=Path, default=datasets_root / "hand-keypoints")
    ap.add_argument("--freihand-eval-dir", type=Path, default=datasets_root / "ood_bench" / "freihand_eval" / "extracted")
    ap.add_argument("--coco-val-dir", type=Path, default=datasets_root / "ood_bench" / "coco_wholebody" / "extracted" / "val2017")
    ap.add_argument(
        "--hagrid-test-dir",
        type=Path,
        default=REPO_ROOT / "data" / "rgb-hagrid" / "a95c8e47b17dc2fc28f85294461114d8719bf0bb" / "data" / "test",
    )
    ap.add_argument("--output-zip", type=Path, default=datasets_root / "hand_pose_v4_extra_train.zip")
    ap.add_argument("--verify-dir", type=Path, default=REPO_ROOT / "benchmark" / "results" / "v4_prep_verify")
    args = ap.parse_args(argv)

    manifest = build_extra_bundle(
        output_zip=args.output_zip,
        verify_dir=args.verify_dir,
        cmu_dir=args.cmu_dir,
        aug_dir=args.aug_dir if args.include_aug_10m else None,
        hk_dir=args.hk_dir,
        freihand_eval_dir=args.freihand_eval_dir,
        coco_val_dir=args.coco_val_dir,
        hagrid_test_dir=args.hagrid_test_dir,
        strict_ood=True,
    )
    summary = {k: v for k, v in manifest.items() if k != "tags"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
