"""Formal unit & regression tests covering Tri-Head model, SDPA, --init-from, RNG workers, centerline setbacks,
topological coverage, IGNORE-zone rasterization, atomic checkpoint fallback & spatial leakage detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from rasterio.transform import from_bounds
from segmentation_models_pytorch.encoders.mix_transformer import Attention as MiTAttention
from shapely.geometry import LineString, Polygon, shape
from shapely.ops import unary_union

from mpzp_seg.augment import ArchivalScanTransform
from mpzp_seg.dataset import validate_sample_arrays
from mpzp_seg.geometry import (
    BBox2180,
    count_spatial_split_leakage,
    rasterize_setbacks,
    rasterize_zones,
)
from mpzp_seg.losses import MPZPTriHeadLoss
from mpzp_seg.model import (
    _ORIGINAL_MIT_ATTENTION_FORWARD,
    _mit_attention_sdpa_forward,
    build_model,
)
from mpzp_seg.polygonize import load_checkpoint_model, polygonize_predictions, vectorize_setback_lines
from mpzp_seg.taxonomy import (
    IGNORE_INDEX,
    NUM_CLASSES,
    SETBACK_NUM_CLASSES,
    setback_type_to_class_id,
)
from mpzp_seg.train import _load_resume_checkpoint, atomic_torch_save, build_optimizer, make_worker_init_fn, run_training


def test_validate_sample_arrays_accepts_valid_and_rejects_corrupt_class() -> None:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    msk = np.zeros((64, 64), dtype=np.uint8)
    msk[10:20, 10:20] = 3
    msk[0:2, :] = IGNORE_INDEX
    bnd = np.zeros((64, 64), dtype=np.uint8)
    stb = np.full((64, 64), IGNORE_INDEX, dtype=np.uint8)
    validate_sample_arrays(img, msk, bnd, "valid_tile", setback=stb)

    bad_msk = msk.copy()
    bad_msk[5, 5] = 99
    with pytest.raises(ValueError, match="Invalid class IDs"):
        validate_sample_arrays(img, bad_msk, bnd, "corrupt_tile", setback=stb)

    bad_stb = np.zeros((64, 64), dtype=np.uint8)
    bad_stb[4, 4] = 9
    with pytest.raises(ValueError, match="Invalid setback IDs"):
        validate_sample_arrays(img, msk, bnd, "corrupt_stb", setback=bad_stb)


def test_validate_sample_arrays_rejects_shape_mismatch() -> None:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    msk = np.zeros((32, 32), dtype=np.uint8)
    bnd = np.zeros((64, 64), dtype=np.uint8)
    with pytest.raises(ValueError, match="shape"):
        validate_sample_arrays(img, msk, bnd, "mismatch_tile")


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("NIEPRZEKRACZALNE LINIE ZABUDOWY", 1),
        ("OBOWIĄZUJĄCE LINIE ZABUDOWY", 2),
        ("LZN", 1),
        ("LZI", 1),
        ("LZO", 2),
        ("LZO_C", 2),
        ("nieprzekraczalna_linia_zabudowy", 1),
        ("obowiazujaca_linia_zabudowy", 2),
        ("elewacje_eksponowane", 0),
        (None, 0),
    ],
)
def test_setback_type_taxonomy(raw: str | None, expected: int) -> None:
    assert setback_type_to_class_id(raw) == expected


def test_mit_sdpa_exact_numerical_parity() -> None:
    """F3 regression test: fused SDPA MiT attention matches original SMP attention to < 1e-5."""
    attn = MiTAttention(dim=64, num_heads=2, sr_ratio=4).eval()
    x_tok = torch.randn(2, 16 * 16, 64)
    with torch.no_grad():
        ref = _ORIGINAL_MIT_ATTENTION_FORWARD(attn, x_tok, 16, 16)
        got = _mit_attention_sdpa_forward(attn, x_tok, 16, 16)
    assert float((ref - got).abs().max().item()) < 1e-5


def test_tri_head_model_and_partially_supervised_loss() -> None:
    model = build_model(arch="resnet18_unet", num_classes=NUM_CLASSES, pretrained=False)
    x = torch.randn(2, 3, 128, 128)
    y = torch.randint(0, NUM_CLASSES, (2, 128, 128), dtype=torch.long)
    y[:, :4, :] = IGNORE_INDEX
    b = (torch.rand(2, 1, 128, 128) > 0.9).float()
    s = torch.full((2, 128, 128), IGNORE_INDEX, dtype=torch.long)
    s[0] = 0
    s[0, 30:34, 10:110] = 1
    s[0, 80:84, 20:90] = 2

    out = model(x)
    assert out["zone_logits"].shape == (2, NUM_CLASSES, 128, 128)
    assert out["boundary_logits"].shape == (2, 1, 128, 128)
    assert out["setback_logits"].shape == (2, SETBACK_NUM_CLASSES, 128, 128)

    criterion = MPZPTriHeadLoss()
    losses = criterion(out, y, b, s)
    assert torch.isfinite(losses["loss"])
    assert float(losses["loss_setback"]) > 0.0
    losses["loss"].backward()

    s_all_ign = torch.full((2, 128, 128), IGNORE_INDEX, dtype=torch.long)
    losses_ign = criterion(model(x), y, b, s_all_ign)
    assert float(losses_ign["loss_setback"]) == 0.0


def test_setback_centerline_roundtrip_all_shapes() -> None:
    """F7 & F17 regression test: straight, diagonal, L-shape & closed ring round-trip within < 2% length."""
    bbox = BBox2180(360_000.0, 500_000.0, 360_512.0, 500_512.0)  # 0.5 m/px
    tf = bbox.to_affine(1024, 1024)
    cases = {
        "straight": LineString([(360_100, 500_250), (360_300, 500_250)]),
        "diagonal": LineString([(360_100, 500_100), (360_300, 500_260)]),
        "l_shape": LineString([(360_100, 500_120), (360_300, 500_120), (360_300, 500_285)]),
        "closed_ring": LineString(
            [(360_120, 500_120), (360_270, 500_120), (360_270, 500_220), (360_120, 500_220), (360_120, 500_120)]
        ),
    }
    for name, ls in cases.items():
        mask = rasterize_setbacks([(ls, 1)], bbox, width=1024, height=1024, line_px=4, has_setback_gt=True)
        feats = vectorize_setback_lines(mask, tf)
        assert len(feats) == 1, f"{name}: expected 1 line, got {len(feats)}"
        got = shape(feats[0]["geometry"])
        assert got.is_valid
        err_pct = abs(got.length - ls.length) / ls.length * 100.0
        assert err_pct < 2.0, f"{name}: length error {err_pct:.2f}% >= 2.0%"


def test_topological_coverage_zero_sliver_gaps_and_crs_2180() -> None:
    """F13 & F14 regression test: zero gaps/overlaps between neighboring zones + GDAL CRS member."""
    bbox = BBox2180(358_000.0, 504_000.0, 358_512.0, 504_512.0)
    tf = bbox.to_affine(256, 256)
    cm = np.zeros((256, 256), dtype=np.uint8)
    cm[20:220, 20:128] = 1
    cm[20:220, 128:236] = 4
    conf = np.full((256, 256), 0.90, dtype=np.float32)
    conf[:, 125:131] = 0.55
    bnd = np.zeros((256, 256), dtype=np.float32)
    bnd[:, 126:130] = 0.92
    stb = np.zeros((256, 256), dtype=np.uint8)
    stb[30:34, 40:200] = 2

    fc_2180 = polygonize_predictions(cm, conf, bnd, tf, src_crs="EPSG:2180", setback_mask=stb, export_wgs84=False)
    assert fc_2180["crs"]["properties"]["name"] == "urn:ogc:def:crs:EPSG::2180"
    polys = [shape(f["geometry"]) for f in fc_2180["features"] if f["properties"]["feature_type"] == "zoning_polygon"]
    lines = [f for f in fc_2180["features"] if f["properties"]["feature_type"] == "setback_line"]
    assert len(polys) == 2
    assert len(lines) == 1
    assert polys[0].intersection(polys[1]).area < 1e-6
    expected_area = (200 * 216) * (2.0 * 2.0)
    assert abs(unary_union(polys).area - expected_area) / expected_area < 0.005

    fc_wgs = polygonize_predictions(cm, conf, bnd, tf, src_crs="EPSG:2180", setback_mask=stb, export_wgs84=True)
    assert fc_wgs["crs_name"] == "EPSG:4326"
    assert "crs" not in fc_wgs
    for feat in fc_wgs["features"]:
        g = shape(feat["geometry"])
        assert g.is_valid
        minx, miny, maxx, maxy = g.bounds
        assert 14.0 <= minx <= maxx <= 24.5
        assert 49.0 <= miny <= maxy <= 55.0


def test_watershed_splits_adjacent_same_class_instances_with_zero_gap() -> None:
    """Two adjacent same-class MN zones separated by predicted boundary -> 2 polygons, 0 gap/overlap."""
    bbox = BBox2180(358_000.0, 504_000.0, 358_512.0, 504_512.0)
    tf = bbox.to_affine(256, 256)
    cm = np.zeros((256, 256), dtype=np.uint8)
    cm[20:220, 20:236] = 1  # Continuous MN across BOTH left (1.MN) and right (2.MN) plots!
    conf = np.full((256, 256), 0.92, dtype=np.float32)
    bnd = np.zeros((256, 256), dtype=np.float32)
    bnd[20:220, 126:130] = 0.95  # Confident 4px predicted boundary dividing 1.MN | 2.MN

    fc = polygonize_predictions(cm, conf, bnd, tf, src_crs="EPSG:2180", min_area_px=64, export_wgs84=False)
    polys = [shape(f["geometry"]) for f in fc["features"] if f["properties"]["feature_type"] == "zoning_polygon"]
    assert len(polys) == 2, f"Expected 2 separated same-class MN polygons, got {len(polys)}"
    assert all(f["properties"]["class_code"] == "MN" for f in fc["features"] if f["properties"]["feature_type"] == "zoning_polygon")
    assert polys[0].intersection(polys[1]).area < 1e-6, "Adjacent same-class polygons must not overlap"
    expected_area = (200 * 216) * (2.0 * 2.0)
    assert abs(unary_union(polys).area - expected_area) / expected_area < 0.005, "Sliver gap between adjacent same-class zones!"


def test_watershed_preserves_narrow_confident_strip_inside_boundary_band() -> None:
    """Narrow 6px confident strip inside a 12px boundary band must not be swallowed by neighbors."""
    bbox = BBox2180(358_000.0, 504_000.0, 358_512.0, 504_512.0)
    tf = bbox.to_affine(256, 256)
    cm = np.zeros((256, 256), dtype=np.uint8)
    cm[20:220, 20:236] = 1
    cm[20:220, 125:131] = 2  # Narrow 6px confident strip (e.g., thin road / MW / green belt)
    conf = np.full((256, 256), 0.92, dtype=np.float32)
    bnd = np.zeros((256, 256), dtype=np.float32)
    bnd[20:220, 122:134] = 0.90  # Boundary band wider than the 6px strip

    fc = polygonize_predictions(cm, conf, bnd, tf, src_crs="EPSG:2180", min_area_px=64, export_wgs84=False)
    z_feats = [f for f in fc["features"] if f["properties"]["feature_type"] == "zoning_polygon"]
    codes = sorted(f["properties"]["class_code"] for f in z_feats)
    assert codes == ["MN", "MN", "MW"], f"Narrow confident strip swallowed! got {codes}"
    polys = [shape(f["geometry"]) for f in z_feats]
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            assert polys[i].intersection(polys[j]).area < 1e-6


def test_build_optimizer_differential_lr_and_staged_checkpoint(tmp_path: Path) -> None:
    """Verify differential LR (head 1.0x vs encoder 0.25x) and local SSD -> Drive atomic checkpoint staging."""
    model = build_model("resnet18_unet", pretrained=False)
    opt = build_optimizer(model, lr=3e-4, weight_decay=1e-2, encoder_lr_mult=0.25, device=torch.device("cpu"))
    assert len(opt.param_groups) == 2
    assert pytest.approx(opt.param_groups[0]["lr"], rel=1e-6) == 3e-4
    assert pytest.approx(opt.param_groups[1]["lr"], rel=1e-6) == 7.5e-5
    grouped_n = sum(len(g["params"]) for g in opt.param_groups)
    total_n = sum(1 for p in model.parameters() if p.requires_grad)
    assert grouped_n == total_n

    stage_dir = tmp_path / "local_nvme"
    drive_dir = tmp_path / "drive_fuse"
    target = drive_dir / "last.pt"
    backup = drive_dir / "last_prev.pt"
    atomic_torch_save({"epoch": 0, "v": 1}, target, backup_path=backup, stage_dir=stage_dir)
    assert target.exists() and (stage_dir / "last.pt").exists()
    atomic_torch_save({"epoch": 1, "v": 2}, target, backup_path=backup, stage_dir=stage_dir)
    assert backup.exists()
    assert torch.load(target, weights_only=False)["epoch"] == 1
    assert torch.load(backup, weights_only=False)["epoch"] == 0


def test_load_checkpoint_model_supports_safetensors(tmp_path: Path) -> None:
    """Verify inference & Gradio demo cleanly load `.safetensors` weights."""
    from safetensors.torch import save_file as save_safetensors

    model = build_model("resnet18_unet", pretrained=False).eval()
    st_path = tmp_path / "mpzp-seg-base.safetensors"
    save_safetensors({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(st_path))

    loaded, arch, tile_sz = load_checkpoint_model(st_path, torch.device("cpu"), default_arch="resnet18_unet", default_tile_size=256)
    assert arch == "resnet18_unet" and tile_sz == 256
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        o1 = model(x)["zone_logits"]
        o2 = loaded(x)["zone_logits"]
    assert torch.allclose(o1, o2, atol=1e-6)


def test_colab_notebook_in_kernel_mpzp_import_has_sys_path_guard() -> None:
    """Every Colab code cell importing mpzp_seg in-kernel must inject src/ into sys.path first."""
    import json

    nb_path = Path(__file__).resolve().parent.parent / "notebooks/colab_h100_train.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    found_import_cell = False
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "import mpzp_seg" in src or "from mpzp_seg" in src:
            found_import_cell = True
            pos_path = src.find("sys.path.insert(0,")
            pos_cache = src.find("invalidate_caches()")
            pos_imp = min(p for p in [src.find("import mpzp_seg"), src.find("from mpzp_seg")] if p >= 0)
            assert pos_path >= 0 and pos_path < pos_imp, f"Cell {idx} imports mpzp_seg before sys.path.insert!"
            assert pos_cache >= 0 and pos_cache < pos_imp, f"Cell {idx} missing importlib.invalidate_caches()!"
    assert found_import_cell, "Expected Colab notebook to contain mpzp_seg import cells"


def test_ignore_index_zone_burns_255_not_bg() -> None:
    """Unparseable/BD zones burn as 255 (IGNORE), never BG (0), and preserve dividing borders."""
    bbox = BBox2180(358_000.0, 504_000.0, 358_256.0, 504_256.0)
    p_mn = Polygon([(358_020, 504_020), (358_120, 504_020), (358_120, 504_220), (358_020, 504_220)])
    p_bd = Polygon([(358_120, 504_020), (358_230, 504_020), (358_230, 504_220), (358_120, 504_220)])
    msk, bnd = rasterize_zones([(p_mn, 1), (p_bd, IGNORE_INDEX)], bbox, width=256, height=256, boundary_px=3)
    assert np.any(msk == 1)
    assert np.any(msk == IGNORE_INDEX)
    assert np.any(bnd[:, 118:123] > 0)


def test_worker_reseed_yields_distinct_augmentations_and_native_val_scale() -> None:
    """Verify distinct worker RNG streams and zero 2x downscale in native-scale validation."""
    img = np.full((1024, 1024, 3), 230, dtype=np.uint8)
    img[300:700, 300:700] = (240, 210, 120)
    msk = np.zeros((1024, 1024), dtype=np.uint8)
    msk[300:700, 300:700] = 1
    bnd = np.zeros((1024, 1024), dtype=np.uint8)
    bnd[510:513, 300:700] = 255  # Exact 3 px horizontal boundary through tile center

    tf_a = ArchivalScanTransform(img_size=512, is_train=True, seed=42)
    tf_b = ArchivalScanTransform(img_size=512, is_train=True, seed=42)
    tf_a.reseed(1001)
    tf_b.reseed(2002)
    ia, ma, _, _ = tf_a(img, msk, bnd)
    ib, mb, _, _ = tf_b(img, msk, bnd)
    assert not np.array_equal(ia, ib), "Reseeded workers must produce distinct augmented images!"

    # Native validation center-crop preserves exact 3px boundary width (no 2x downscale aliasing)
    tf_val = ArchivalScanTransform(img_size=512, is_train=False, native_val_scale=True)
    _, _, bv, _ = tf_val(img, msk, bnd)
    assert bv.shape == (512, 512)
    col_thickness = int(np.sum(bv[:, 256] > 127))
    assert col_thickness == 3, f"Expected exact 3px native boundary, got {col_thickness}px"


def test_dataloader_two_workers_produce_distinct_augmentations(tmp_path: Path) -> None:
    """Multiprocessing DataLoader test: 2 workers reading identical tiles yield distinct augmented tensors."""
    from torch.utils.data import DataLoader
    from mpzp_seg.dataset import MPZPTileDataset

    cdir = tmp_path / "train/poznan"
    cdir.mkdir(parents=True)
    img = np.full((256, 256, 3), 235, dtype=np.uint8)
    img[40:200, 40:200] = (240, 210, 120)
    msk = np.zeros((256, 256), dtype=np.uint8)
    msk[40:200, 40:200] = 1
    bnd = np.zeros((256, 256), dtype=np.uint8)
    bnd[40:43, 40:200] = 255
    stb = np.full((256, 256), IGNORE_INDEX, dtype=np.uint8)
    for i in range(4):
        Image.fromarray(img).save(cdir / f"same_{i}_img.jpg")
        Image.fromarray(msk).save(cdir / f"same_{i}_mask.png")
        Image.fromarray(bnd).save(cdir / f"same_{i}_bnd.png")
        Image.fromarray(stb).save(cdir / f"same_{i}_setback.png")

    ds = MPZPTileDataset(tmp_path, split="train", img_size=128, is_train=True, seed=42)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, worker_init_fn=make_worker_init_fn(42))
    tensors = [batch["image"][0] for batch in loader]
    # Item 0 is processed by worker 0, item 1 by worker 1 (both identical source images!)
    assert not torch.equal(tensors[0], tensors[1]), "Worker 0 and Worker 1 produced identical augmentations!"


def test_spatial_leakage_detector_catches_overlap_and_passes_clean_blocks() -> None:
    """Verify spatial leakage detector catches duplicate bboxes, cross-split overlaps, and buffer violations."""
    bad = [
        {"city": "gdansk", "plan_id": "p1", "split": "train", "res_m": 0.5, "minx": 0, "miny": 0, "maxx": 512, "maxy": 512},
        {"city": "gdansk", "plan_id": "p2", "split": "test", "res_m": 0.5, "minx": 0, "miny": 0, "maxx": 512, "maxy": 512},
    ]
    res_bad = count_spatial_split_leakage(bad, buffer_m=256.0)
    assert res_bad["duplicate_bbox_count"] == 1
    assert res_bad["cross_split_overlap_count"] == 1
    assert res_bad["train_eval_buffer_violation_count"] == 1

    clean = [
        {"city": "gdansk", "plan_id": "p1", "split": "train", "res_m": 0.5, "minx": 0, "miny": 0, "maxx": 512, "maxy": 512},
        {"city": "gdansk", "plan_id": "p2", "split": "test", "res_m": 0.5, "minx": 2048, "miny": 0, "maxx": 2560, "maxy": 512},
    ]
    res_clean = count_spatial_split_leakage(clean, buffer_m=256.0)
    assert res_clean == {"duplicate_bbox_count": 0, "cross_split_overlap_count": 0, "train_eval_buffer_violation_count": 0}


def test_init_from_resets_lr_and_atomic_ckpt_fallback(tmp_path: Path) -> None:
    """Verify --init-from resets LR/epoch, atomic fallback recovers corrupt last.pt, and missing val raises."""
    # Build tiny synthetic train + val dataset
    data_dir = tmp_path / "tiles"
    for sp in ("train", "val"):
        cdir = data_dir / sp / "poznan"
        cdir.mkdir(parents=True, exist_ok=True)
        for i in range(4):
            img = np.full((128, 128, 3), 200 + i * 5, dtype=np.uint8)
            msk = np.zeros((128, 128), dtype=np.uint8)
            msk[16:96, 16:96] = (i % 4) + 1
            bnd = np.zeros((128, 128), dtype=np.uint8)
            bnd[16:19, 16:96] = 255
            stb = np.zeros((128, 128), dtype=np.uint8)
            stb[40:44, 20:100] = 1
            tid = f"t_{sp}_{i}"
            Image.fromarray(img).save(cdir / f"{tid}_img.jpg")
            Image.fromarray(msk).save(cdir / f"{tid}_mask.png")
            Image.fromarray(bnd).save(cdir / f"{tid}_bnd.png")
            Image.fromarray(stb).save(cdir / f"{tid}_setback.png")

    s1_dir = tmp_path / "s1"
    s1 = run_training(
        {
            "arch": "resnet18_unet",
            "pretrained": False,
            "data_dir": str(data_dir),
            "out_dir": str(s1_dir),
            "checkpoint_dir": str(s1_dir),
            "epochs": 1,
            "batch_size": 2,
            "img_size": 64,
            "val_img_size": 128,
            "lr": 3e-4,
            "device": "cpu",
            "max_steps": 2,
        }
    )
    assert Path(s1["best_ckpt"]).exists()

    # Stage 2 via init_from MUST run fresh epochs at lr=1.2e-4 and unconditionally write best_miou.pt
    s2_dir = tmp_path / "s2"
    s2 = run_training(
        {
            "arch": "resnet18_unet",
            "pretrained": False,
            "data_dir": str(data_dir),
            "out_dir": str(s2_dir),
            "checkpoint_dir": str(s2_dir),
            "init_from": str(s1_dir / "best_miou.pt"),
            "epochs": 2,
            "batch_size": 2,
            "img_size": 128,
            "val_img_size": 128,
            "lr": 1.2e-4,
            "device": "cpu",
            "max_steps": 2,
        }
    )
    assert s2["steps_run"] == 4
    assert Path(s2["best_ckpt"]).exists()
    assert (s2_dir / "mpzp-seg-base.safetensors").exists()
    st2 = torch.load(s2_dir / "last.pt", map_location="cpu", weights_only=False)
    assert pytest.approx(st2["scheduler"]["base_lrs"][0], rel=1e-4) == 1.2e-4

    # Corrupt last.pt and verify fallback to last_prev.pt succeeds
    assert (s2_dir / "last_prev.pt").exists()
    (s2_dir / "last.pt").write_bytes(b"CORRUPTED_TRUNCATED_DRIVE_FUSE")
    recovered = _load_resume_checkpoint(s2_dir / "last.pt", s2_dir / "last_prev.pt", torch.device("cpu"))
    assert recovered is not None and "model" in recovered

    # Missing val split raises loudly when dry_run=False
    no_val = tmp_path / "no_val"
    (no_val / "train/poznan").mkdir(parents=True)
    for f in (data_dir / "train/poznan").iterdir():
        (no_val / "train/poznan" / f.name).write_bytes(f.read_bytes())
    with pytest.raises(FileNotFoundError, match="Validation split missing"):
        run_training(
            {
                "arch": "resnet18_unet",
                "pretrained": False,
                "data_dir": str(no_val),
                "out_dir": str(tmp_path / "fail_out"),
                "epochs": 1,
                "batch_size": 2,
                "img_size": 64,
                "device": "cpu",
            }
        )
