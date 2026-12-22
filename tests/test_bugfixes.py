"""Regression tests for bugs found during the full codebase review."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from jpegai import cli
from jpegai.coder import brm
from jpegai.codestream import container
from jpegai.config import load_config
from jpegai.data import salvage_zip
from jpegai.eval import ablation, bdrate, metrics
from jpegai.models import build_any_model
from jpegai.models.cdf import build_cdf_table
from jpegai.models.entropy import FactorizedPrior
from jpegai.models.gain import DELTA_BETA_MAX, DELTA_BETA_MIN, GainUnit
from jpegai.models.tools.rvs import pool_sigma
from jpegai.models.twobranch import TwoBranchCodec
from jpegai.train.loop import delta_beta_check, roundtrip_check


def _vr_mcm_model():
    cfg = load_config("tierA")
    torch.manual_seed(0)
    m = build_any_model(cfg, "twobranch-vr-mcm")
    with torch.no_grad():
        # Force a clearly non-unit gain vector so unscaled vs scaled residuals diverge.
        m.branch_y.gain.vector.fill_(250.0)
        m.branch_uv.gain.vector.fill_(300.0)
    m.eval()
    m.update(force=True)
    return m


def test_roundtrip_check_scales_residuals_for_gain_models():
    from jpegai.models.selftest import _excite_two_branch

    m = _vr_mcm_model()
    # Moderate excitation so latents span bins without escaping the CDF tables.
    _excite_two_branch(m, ga=25.0, ha=20.0, hs=20.0, hs_bias=2.5)
    m.update(force=True)
    x = torch.rand(3, 128, 128)
    rt = roundtrip_check(m, [x], torch.device("cpu"), index=0)
    assert rt["y_exact"] is True
    assert rt["z_exact"] is True
    assert rt["y_uv_exact"] is True
    assert rt["z_uv_exact"] is True
    assert rt["y_oor_pct"] == 0.0
    # With unscaled residuals and gain.vector=250/300 this gap is tens of percent.
    assert abs(rt["gap_q_pct"]) < 1.0
    assert abs(rt["gap_y_pct"]) < 1.0
    assert abs(rt["gap_y_uv_pct"]) < 1.0


def test_variable_rate_from_checkpoint_reads_meta_tier(tmp_path: Path):
    from jpegai.eval.neural import VariableRateCodec

    ck = tmp_path / "final.pt"
    torch.save({"meta": {"tier": "full", "model": "twobranch-vr-mcm"}}, ck)
    vr = VariableRateCodec.from_checkpoint(ck)
    assert vr.tier == "full"


def test_delta_beta_check_saturation_uses_unshifted_isigma_and_both_ends():
    m = _vr_mcm_model()
    x = torch.rand(3, 64, 64)
    db = delta_beta_check(m, [x], torch.device("cpu"), index=0,
                          points=[DELTA_BETA_MIN, 0, DELTA_BETA_MAX])
    # Recompute true saturation on unshifted I_sigma at both ends explicitly.
    with torch.no_grad():
        lo_ref = m(x.unsqueeze(0), noise=False, ste=True, delta_beta=DELTA_BETA_MIN)
        hi_ref = m(x.unsqueeze(0), noise=False, ste=True, delta_beta=DELTA_BETA_MAX)
        base_lo = m.branch_y.predict(lo_ref["z_hat"], quantise=False)["i_sigma"]
        base_hi = m.branch_y.predict(hi_ref["z_hat"], quantise=False)["i_sigma"]
        sat_lo = m.branch_y.gain.saturation(
            base_lo, lo_ref["gain_offset"], max_index=m.sigma_index.max_index)
        sat_hi = m.branch_y.gain.saturation(
            base_hi, hi_ref["gain_offset"], max_index=m.sigma_index.max_index)
    assert db["beta_sat_low"] == pytest.approx(100.0 * sat_lo["low"])
    assert db["beta_sat_high"] == pytest.approx(100.0 * sat_hi["high"])


def test_factorized_prior_upper_tail_uses_channel_boundary():
    eb = FactorizedPrior(2)
    with torch.no_grad():
        # Give channel 0 a wide row and channel 1 a narrow row by overriding _density_extent.
        eb.eval()
        minima = torch.tensor([10, 1], dtype=torch.int32)
        maxima = torch.tensor([10, 1], dtype=torch.int32)
        with patch.object(eb, "_density_extent", return_value=(minima, maxima)):
            captured = {}

            def spy(pmfs, tails, lengths, precision=16):
                captured["tails"] = tails.copy()
                captured["lengths"] = lengths.copy()
                return build_cdf_table(pmfs, tails, lengths, precision=precision)

            with patch("jpegai.models.entropy.build_cdf_table", side_effect=spy):
                eb.update(force=True)

        # Evaluate channel 1 explicitly (shape [2, 1, 21]), at boundary v=+1 (index 2).
        samples = (torch.arange(21, dtype=torch.float32) - 1.0).view(1, 1, -1).expand(2, 1, -1)
        _, lower, upper = eb._likelihood(samples, stop_gradient=True)
        expected_ch1 = float(torch.sigmoid(lower[1, 0, 0]) + torch.sigmoid(-upper[1, 0, 2]))
        wrong_ch1 = float(torch.sigmoid(lower[1, 0, 0]) + torch.sigmoid(-upper[1, 0, -1]))
        assert captured["tails"][1] == pytest.approx(expected_ch1, rel=1e-5)
        assert captured["tails"][1] > wrong_ch1


def test_ablation_does_not_double_count_header_bytes():
    m = _vr_mcm_model()
    x = torch.rand(1, 3, 64, 64)
    pkt = m.compress(x, delta_beta=0)
    expected_bpp = m.packet_bytes(pkt) * 8.0 / (64 * 64)
    curves = ablation.measure_subsets(
        [(m, 0)], [x], {"all-on": None}, torch.device("cpu"), metric_names=["psnr_hvsm"]
    )
    assert curves["all-on"]["bpp"][0] == pytest.approx(expected_bpp, rel=1e-9)


def test_bdrate_tied_rates_empty_overlap_and_skipped_avg():
    r = [0.1, 0.2, 0.2, 0.4, 0.8]
    q = [25.0, 28.0, 29.0, 32.0, 35.0]
    assert np.isfinite(bdrate.bd_psnr(r, q, r, q))
    assert bdrate.overlap_coverage({"bpp": [], "m": []}, {"bpp": [], "m": []}, "m") == (0, 0)
    tbl = bdrate.bd_rate_table(
        {"bpp": [0.1, 0.2, 0.4, 0.8], "m1": [20, 25, 30, 35], "m2": [20, 25, 30, 35]},
        {"bpp": [0.1, 0.2, 0.4, 0.8], "m1": [21, 26, 31, 36], "m2": [21, 26]},
        metrics=["m1", "m2"],
    )
    assert np.isnan(tbl["AVG"])
    assert len(tbl["_skipped"]) == 1


def test_header_bytes_ceils_fractional_bits():
    pkt = {"delta_beta": (0, 0), "q_residual": torch.zeros(1, 1, 4, 4, dtype=torch.int64)}
    with patch("jpegai.models.twobranch.spatial_bits", return_value=16.9):
        assert TwoBranchCodec.header_bytes(pkt) == 3 + 3


def test_compress_rejects_out_of_range_delta_beta():
    m = _vr_mcm_model()
    x = torch.rand(1, 3, 64, 64)
    with pytest.raises(ValueError, match="normative range"):
        m.compress(x, delta_beta=DELTA_BETA_MAX + 1)
    with pytest.raises(ValueError, match="normative range"):
        m.compress(x, delta_beta=DELTA_BETA_MIN - 1)


def test_check_q_validates_shape_and_allows_uint8():
    g = GainUnit(8, log_k=0.2, step=128)
    with pytest.raises(ValueError, match="shape"):
        g.offset(0, torch.zeros(1, 2, 4, 4, dtype=torch.int64))
    q_u8 = torch.full((1, 1, 4, 4), 3, dtype=torch.uint8)
    assert g.offset(0, q_u8).shape == (1, 8, 4, 4)


def test_build_cdf_table_rejects_negative_pmf_lengths():
    with pytest.raises(ValueError, match="non-negative"):
        build_cdf_table(np.ones((1, 4)), np.array([1e-6]), np.array([-1]))


def test_container_rejects_corrupt_files_and_handles_none_delta_beta(tmp_path: Path):
    pkt = {
        "shape": (64, 64),
        "pad": (0, 0, 0, 0),
        "internal_format": "420",
        "luma": {"y_strings": [b"abc"], "z_strings": [b"d"], "z_shape": (1, 1)},
        "chroma": {"y_strings": [b"ef"], "z_strings": [b"g"], "z_shape": (1, 1)},
        "delta_beta": None,
    }
    p = tmp_path / "ok.jpegai"
    container.write_packet(p, pkt)
    assert "delta_beta" not in container.read_packet(p)

    # Trailing byte rejected.
    p_trail = tmp_path / "trail.jpegai"
    p_trail.write_bytes(p.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="trailing byte"):
        container.read_packet(p_trail)

    # Truncated header rejected.
    p_trunc = tmp_path / "trunc.jpegai"
    raw = p.read_bytes()
    p_trunc.write_bytes(raw[:12])
    with pytest.raises(ValueError, match="truncated"):
        container.read_packet(p_trunc)

    # Negative stream length rejected.
    magic, ver, hlen = struct.unpack(">4sBI", raw[:9])
    hdr = json.loads(raw[9:9 + hlen].decode("utf-8"))
    hdr["branches"]["luma"]["y"] = [-1]
    bad_hdr = json.dumps(hdr).encode("utf-8")
    p_neg = tmp_path / "neg.jpegai"
    p_neg.write_bytes(struct.pack(">4sBI", magic, ver, len(bad_hdr)) + bad_hdr + raw[9 + hlen:])
    with pytest.raises(ValueError, match="out of payload bounds"):
        container.read_packet(p_neg)

    # Non-integer q_residual dtype rejected.
    with pytest.raises(ValueError, match="integer"):
        container._decode_tensor({"shape": [2], "dtype": "<f4", "nbytes": 8}, b"\x00" * 8)


def test_salvage_zip_blocks_sibling_prefix_traversal(tmp_path: Path):
    out_root = tmp_path / "out"
    out_root.mkdir()
    entry = salvage_zip.Entry("../out_evil/pwn.txt", 0, 0, 4, 4, 0, False)
    ok, note = salvage_zip.extract(entry, memoryview(b"evil"), out_root)
    assert not ok
    assert "escapes" in note


def test_pool_sigma_exact_half_integer_boundary():
    # Sum = 32*1 + 32*0 = 32 -> (32 + 32) // 64 = 1 exactly.
    t = torch.zeros(1, 1, 8, 8, dtype=torch.float32)
    t[:, :, :4, :] = 1.0
    assert int(pool_sigma(t, 100)[0, 0, 0, 0]) == 1


def test_brm_band_edge_returns_hi_when_all_points_below_goal():
    class _FakeSearch:
        def probe(self, d):
            return brm.RatePoint(delta_beta=d, bpp=0.1 + 0.0001 * d, nbytes=0, packet={})

    d, edge = brm._band_edge(_FakeSearch(), 0, 10, goal=1.0, below=False, budget=10)
    assert (d, edge) == (10, True)


def test_psnr_hvs_m_pads_partial_blocks():
    ref = torch.rand(1, 3, 13, 15)
    tst = (ref + 0.05 * torch.randn_like(ref)).clamp(0, 1)
    out = metrics.psnr_hvs_m(ref, tst)
    assert np.isfinite(out["psnr_hvs"])
    assert np.isfinite(out["psnr_hvsm"])


def test_compute_all_skips_approx_psnr_hvs_when_ref_backend_present():
    ref = torch.rand(1, 3, 32, 32)
    tst = (ref + 0.02 * torch.randn_like(ref)).clamp(0, 1)
    with patch.object(metrics, "_ref_psnr_hvs", return_value=(40.0, 41.0)):
        out = metrics.compute_all(ref, tst, metrics=["psnr_hvsm"], include_psnr=True)
    assert "psnr_hvs" not in out


def test_cli_decode_rejects_out_of_bounds_crop(tmp_path: Path):
    m = _vr_mcm_model()
    x = torch.rand(1, 3, 64, 64)
    pkt = m.compress(x, delta_beta=0)
    inp = tmp_path / "in.jpegai"
    container.write_packet(inp, pkt)
    args = cli.build_parser().parse_args([
        "decode", str(inp), str(tmp_path / "out.png"),
        "--checkpoint", "dummy.pt", "--crop", "50,0,20,10",
    ])
    with patch.object(cli, "_load_model", return_value=(m, {"model": "twobranch-vr-mcm"}, torch.device("cpu"))):
        with pytest.raises(SystemExit, match="out of bounds"):
            cli.cmd_decode(args)
