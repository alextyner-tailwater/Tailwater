"""Built-in Stage 1 as a fixed layer after the heads (tailwater.stage1_layer + HeadsOnlyV4.forward)."""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("e3nn")

from tailwater.stage1_layer import (attach_stage1, find_stage1_latents, load_stage1_shift,  # noqa: E402
                                    resolve_stage1, store_latents_in_embeddings)

from tailwater.finetune_heads import _DEFAULT_HEADS_CHECKPOINT_V5 as HEAD   # noqa: E402  (installed or source copy)


class G:                                    # minimal stand-in for a PyG Data with the fields the head reads
    pass


def graph(n=3, seed=0):
    from tailwater import load_heads_only_checkpoint
    head = load_heads_only_checkpoint(HEAD, map_location="cpu").eval()
    rng = torch.Generator().manual_seed(seed)
    g = G()
    dim = head.irreps_in.dim
    g.f_out = torch.randn(n, dim, generator=rng)
    src = torch.arange(n).repeat_interleave(n)
    dst = torch.arange(n).repeat(n)
    g.edge_index = torch.stack([src, dst])
    g.edge_feat = torch.randn(n * n, dim, generator=rng)
    g.edge_vectors = torch.randn(n * n, 3, generator=rng) * (src != dst).unsqueeze(1)
    nf = torch.zeros(n, 109 + 26)
    nf[:, 30] = 1                           # one element
    nf[:, 109:109 + 18] = 1
    g.node_features = nf
    g.pos = torch.rand(n, 3, generator=rng) * 4
    return head, g


def test_layer_adds_U_to_every_orbital_and_nothing_else():
    head, g = graph()
    with torch.inference_mode():
        e0, o0 = head(g)
        g.stage1_U = torch.tensor([0.1, -0.2, 0.05])
        e1, o1 = head(g)
    assert torch.equal(e0, e1)                                   # hoppings untouched
    d = (o1 - o0)
    eye = torch.eye(o0.shape[1])
    assert torch.allclose(d[..., 0], g.stage1_U.view(-1, 1, 1) * eye, atol=1e-6)
    assert float(d[..., 1].abs().max()) == 0.0


def _write_latents(path, U, pos, applied=1):
    np.savez(path, U_s1=np.asarray(U, float), positions=np.asarray(pos, float), stage1_applied=applied,
             phi=np.zeros(len(U)))


def test_resolve_auto_finds_latents_next_to_the_target(tmp_path):
    _, g = graph()
    _write_latents(tmp_path / "lr_heads.npz", [0.1, 0.2, 0.3], g.pos.numpy())
    npz = tmp_path / "wannier90_hr.npz"
    npz.write_bytes(b"")
    U = resolve_stage1(g, "auto", str(npz), verbose=False)
    assert np.allclose(U, [0.1, 0.2, 0.3]) and torch.allclose(g.stage1_U, torch.tensor([0.1, 0.2, 0.3]))
    assert find_stage1_latents(str(npz)) == str(tmp_path / "lr_heads.npz")


def test_resolve_refuses_a_stage1_target_without_latents(tmp_path):
    _, g = graph()
    (tmp_path / "meta.json").write_text(json.dumps({"stage1": {"applied": True, "U_min": -0.19, "U_max": 0.17}}))
    with pytest.raises(ValueError, match="return_long_range"):
        resolve_stage1(g, "auto", str(tmp_path / "wannier90_hr.npz"), verbose=False)
    # single material (U ~ 0): no latents needed
    (tmp_path / "meta.json").write_text(json.dumps({"stage1": {"applied": True, "U_min": 0.0, "U_max": 2e-4}}))
    assert resolve_stage1(g, "auto", str(tmp_path / "wannier90_hr.npz"), verbose=False) is None
    # explicit off
    assert resolve_stage1(g, False) is None and not hasattr(g, "stage1_U")


def test_payload_latents_win_and_positions_are_checked(tmp_path):
    _, g = graph()
    pkg = {"stage1_latents": {"U_s1": np.array([1., 2., 3.]), "positions": g.pos.numpy(), "stage1_applied": 1}}
    assert np.allclose(resolve_stage1(g, "auto", payload=pkg, verbose=False), [1, 2, 3])
    bad = {"stage1_latents": {"U_s1": np.array([1., 2., 3.]), "positions": g.pos.numpy() + 0.5}}
    with pytest.raises(ValueError, match="positions"):
        resolve_stage1(g, "auto", payload=bad, verbose=False)
    with pytest.raises(ValueError, match="atoms"):
        load_stage1_shift({"U_s1": np.zeros(2)}, n_atoms=3)
    # positions compared modulo the lattice (the API wraps them)
    LM = np.eye(3) * 5.0
    U = load_stage1_shift({"U_s1": np.zeros(3), "positions": g.pos.numpy() + 5.0}, n_atoms=3,
                          positions=g.pos.numpy(), LM=LM)
    assert U.shape == (3,)
    # not applied -> zeros
    assert not load_stage1_shift({"U_s1": np.ones(3), "stage1_applied": 0}).any()


def test_store_latents_in_embeddings(tmp_path):
    _, g = graph()
    emb = tmp_path / "embeddings.pt"
    torch.save({"data": {"x": 1}}, emb)
    _write_latents(tmp_path / "lr_heads.npz", [0.1, 0.2, 0.3], g.pos.numpy())
    assert store_latents_in_embeddings(str(emb))
    pkg = torch.load(emb, weights_only=False)
    assert np.allclose(pkg["stage1_latents"]["U_s1"], [0.1, 0.2, 0.3])
    attach_stage1(g, pkg["stage1_latents"])
    assert g.stage1_U.shape == (3,)
