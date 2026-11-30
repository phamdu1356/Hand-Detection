"""Deterministic unit tests for Phase 2 Colab dataset preparation & zero-leakage enforcement."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from tools.prepare_colab_dataset import (
    build_extra_bundle,
    build_ood_test_blocklist,
    convert_cmu_manual_train,
    format_yolo_pose_line,
)


def _hand_pts_ok(ox=200.0, oy=260.0, scale=80.0) -> np.ndarray:
    """Construct a valid 21x3 (x, y, vis) hand pose matching analyze_hand_keypoints() == 'ok'."""
    pts = np.zeros((21, 3), dtype=np.float64)
    pts[:, 2] = 1.0
    pts[0, :2] = (ox, oy)
    pts[9, :2] = (ox, oy - scale)
    # Thumb tip (4) touches index tip (8)
    pts[1, :2] = (ox - 0.35 * scale, oy - 0.30 * scale)
    pts[2, :2] = (ox - 0.45 * scale, oy - 0.55 * scale)
    pts[3, :2] = (ox - 0.40 * scale, oy - 0.80 * scale)
    pts[4, :2] = (ox - 0.25 * scale, oy - 0.95 * scale)
    pts[5, :2] = (ox - 0.25 * scale, oy - 0.95 * scale)
    pts[6, :2] = (ox - 0.30 * scale, oy - 1.15 * scale)
    pts[7, :2] = (ox - 0.28 * scale, oy - 1.05 * scale)
    pts[8, :2] = (ox - 0.24 * scale, oy - 0.96 * scale)  # dist(4,8)/scale ~= 0.014 < 0.42
    # Middle (9..12), ring (13..16), pinky (17..20) straight up
    for xoff, base in ((0.0, 9), (0.25, 13), (0.45, 17)):
        for step in range(4):
            pts[base + step, :2] = (ox + xoff * scale, oy - (1.0 + 0.38 * step) * scale)
    return pts


def test_format_yolo_pose_line_valid_and_oob_handling():
    pts = _hand_pts_ok(ox=160.0, oy=220.0, scale=60.0)
    kxy = pts[:, :2].copy()
    vis = np.ones(21, dtype=bool)
    # Put pinky tip out of frame -> must serialize as 0.000000 0.000000 0
    kxy[20] = (-15.0, 50.0)
    line = format_yolo_pose_line((80.0, 40.0, 240.0, 240.0), kxy, vis, width=320, height=240)
    assert line is not None
    parts = line.split()
    assert len(parts) == 5 + 63
    assert parts[0] == "0"
    # Keypoint 20 tokens are the last 3 entries
    assert parts[-3:] == ["0.000000", "0.000000", "0"]
    # Keypoint 0 (wrist) is visible (2) at 160/320=0.5, 220/240=0.916667
    assert parts[5] == "0.500000" and parts[7] == "2"

    # Degenerate box or too few visible kpts -> None
    assert format_yolo_pose_line((10.0, 10.0, 10.5, 10.5), kxy, vis, 320, 240) is None
    few = np.zeros(21, dtype=bool)
    few[:4] = True
    assert format_yolo_pose_line((80.0, 40.0, 240.0, 240.0), kxy, few, 320, 240) is None


def test_cmu_manual_train_merges_multihand_and_ignores_manual_test(tmp_path):
    rng = np.random.default_rng(11)
    cmu_root = tmp_path / "cmu"
    tr_dir = cmu_root / "hand_labels" / "manual_train"
    te_dir = cmu_root / "hand_labels" / "manual_test"
    tr_dir.mkdir(parents=True)
    te_dir.mkdir(parents=True)

    im_train = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    im_test = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    # Write byte-identical JPG copies for left & right hands in manual_train
    p_l = tr_dir / "scene01_l.jpg"
    p_r = tr_dir / "scene01_r.jpg"
    cv2.imwrite(str(p_l), im_train)
    p_r.write_bytes(p_l.read_bytes())

    pts_l = _hand_pts_ok(ox=180.0, oy=320.0, scale=70.0)
    pts_r = _hand_pts_ok(ox=460.0, oy=320.0, scale=70.0)
    (tr_dir / "scene01_l.json").write_text(json.dumps({"hand_pts": pts_l.tolist()}), encoding="utf-8")
    (tr_dir / "scene01_r.json").write_text(json.dumps({"hand_pts": pts_r.tolist()}), encoding="utf-8")

    # Put a separate image in manual_test that must be blocked & never exported
    p_te = te_dir / "test01_l.jpg"
    cv2.imwrite(str(p_te), im_test)
    (te_dir / "test01_l.json").write_text(json.dumps({"hand_pts": pts_l.tolist()}), encoding="utf-8")

    block = build_ood_test_blocklist(cmu_dir=cmu_root)
    assert block["counts"]["cmu_manual_test"] == 1

    out_i = tmp_path / "out" / "images"
    out_l = tmp_path / "out" / "labels"
    stats = convert_cmu_manual_train(cmu_root, out_i, out_l, set(block["ood_test_sha256"]), set())
    assert stats["n_images"] == 1
    assert stats["n_hands"] == 2
    assert len(stats["ok_files"]) == 1
    lbl_lines = (out_l / "cmu_tr_00000.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(lbl_lines) == 2


def test_build_extra_bundle_aborts_on_ood_test_leak_and_succeeds_when_clean(tmp_path):
    rng = np.random.default_rng(42)
    cmu_root = tmp_path / "cmu"
    tr_dir = cmu_root / "manual_train"
    te_dir = cmu_root / "manual_test"
    aug_root = tmp_path / "aug"
    hagrid_te = tmp_path / "hagrid_test" / "ok"
    for d in (tr_dir, te_dir, aug_root / "images" / "train", aug_root / "labels" / "train", hagrid_te):
        d.mkdir(parents=True)

    im_cmu = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    im_pos = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    im_neg = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    im_ood = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)

    pts = _hand_pts_ok(ox=250.0, oy=320.0, scale=80.0)
    cv2.imwrite(str(tr_dir / "tr0.jpg"), im_cmu)
    (tr_dir / "tr0.json").write_text(json.dumps({"hand_pts": pts.tolist()}), encoding="utf-8")

    # Clean aug_pos + aug_neg
    cv2.imwrite(str(aug_root / "images" / "train" / "aug_pos_0000.jpg"), im_pos)
    pos_line = format_yolo_pose_line((150.0, 120.0, 340.0, 340.0), pts[:, :2], np.ones(21, dtype=bool), 640, 480)
    assert pos_line is not None
    (aug_root / "labels" / "train" / "aug_pos_0000.txt").write_text(pos_line + "\n", encoding="utf-8")
    cv2.imwrite(str(aug_root / "images" / "train" / "aug_neg_0000.jpg"), im_neg)
    (aug_root / "labels" / "train" / "aug_neg_0000.txt").write_text("", encoding="utf-8")

    # Locked HaGRID test image
    ood_p = hagrid_te / "deadbeef-uuid.jpg"
    cv2.imwrite(str(ood_p), im_ood)

    # 1. Inject a leaked OOD test image into aug_10m -> MUST abort with RuntimeError
    leak_p = aug_root / "images" / "train" / "aug_neg_leak.jpg"
    leak_p.write_bytes(ood_p.read_bytes())
    (aug_root / "labels" / "train" / "aug_neg_leak.txt").write_text("", encoding="utf-8")

    out_zip = tmp_path / "extra.zip"
    with pytest.raises(RuntimeError, match="ZERO-LEAKAGE ABORT"):
        build_extra_bundle(
            output_zip=out_zip,
            cmu_dir=cmu_root,
            aug_dir=aug_root,
            hagrid_test_dir=tmp_path / "hagrid_test",
            strict_ood=True,
        )

    # 2. Remove the leak -> builds cleanly with 0 leaks, manifest, blocklist, and verify PNGs
    leak_p.unlink()
    (aug_root / "labels" / "train" / "aug_neg_leak.txt").unlink()
    verify_dir = tmp_path / "verify"
    manifest = build_extra_bundle(
        output_zip=out_zip,
        verify_dir=verify_dir,
        cmu_dir=cmu_root,
        aug_dir=aug_root,
        hagrid_test_dir=tmp_path / "hagrid_test",
        strict_ood=True,
    )
    assert manifest["ood_test_leaks_verified"] == 0
    assert manifest["total_staged_images"] == 3
    assert manifest["blocklist_counts"]["hagrid_test"] == 1
    assert out_zip.is_file()
    assert len(list(verify_dir.glob("*.png"))) >= 2

    with zipfile.ZipFile(out_zip) as zf:
        names = set(zf.namelist())
        assert "hand_pose_v4_extra/manifest_v4_extra.json" in names
        assert "hand_pose_v4_extra/ood_test_blocklist.json" in names
        assert "hand_pose_v4_extra/labels/train/aug_neg_0000.txt" in names
        assert zf.read("hand_pose_v4_extra/labels/train/aug_neg_0000.txt") == b""
        blk = json.loads(zf.read("hand_pose_v4_extra/ood_test_blocklist.json"))
        assert "deadbeef-uuid" in blk["hagrid_test_uuids"]
