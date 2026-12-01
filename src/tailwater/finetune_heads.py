"""Customer-side fine-tuning on pre-computed backbone embeddings.

This module exposes a single function — `subspace_projection` — that
performs the end-to-end fine-tune + subspace export workflow on a
SINGLE material, using two artifacts from one `project=True` API call:

  * `embed_path`  — the API's embeddings.pt (PyG Data with f_out /
                    edge_feat + structural metadata).
  * `hr_npz_path` — the API's wannier90_hr.npz: the predicted
                    Hamiltonian as a sparse `SparseHR`. Its in-window
                    eigenvalues are the target the heads are refined to
                    reproduce (eigenvalue-only downfolding), so the heads
                    learn a compact Hamiltonian for the chosen energy
                    window.

Use it from another script as::

    from tailwater import subspace_projection
    subspace_projection(
        start_lr     = 1e-4,
        end_lr       = 1e-5,
        num_epochs   = 20,
        energy_range = (-2.0, 2.0),   # eV, relative to E_F
        decay_sigma  = 0.5,
        device       = "cpu",
        save_path    = "./finetune_out",
        embed_path   = "./package/embeddings.pt",
        hr_npz_path  = "./package/wannier90_hr.npz",
    )

Loss modes
----------
With `hr_npz_path`, `loss_mode` is "eig_only" and the fine-tune performs
a genuine downfold: it (1) picks the retained-orbital subspace by band
character (the orbitals carrying the most weight in the in-window bands),
(2) trains the SUBSPACE-restricted H(k) — i.e. the exact model that is
exported — to reproduce the `.npz`'s in-window eigenvalues, and (3)
exports that same downfolded model. Training the downfolded H(k) rather
than the full one is what makes the exported bands match: a model that
fits the full Hamiltonian and is only sliced afterwards discards the
hybridization with the dropped orbitals and comes out wrong.

You can also bring your OWN eigenvalue targets (e.g. DFT band-structure
data) — see `subspace_utils.make_eigenvalue_only_data`; without a fixed
subspace the loss falls back to matching the full H(k)'s bands nearest
the window center.

Advanced: a dense target Hamiltonian may be supplied instead of the
`.npz`, as `graph_output_path` (the API's graph_output.pt), which
additionally enables the H-MSE-based "subspace" and "full" loss modes.
Provide exactly one of `hr_npz_path` or `graph_output_path`.

Per-epoch the function prints the mean per-material eigenvalue loss
(for "subspace" / "eig_only" modes). For "full" mode it prints the
total H MSE since there is no separate eigenvalue term.

Outputs (written to `save_path`)
--------------------------------
::

  HeadsFT_final.pth                 fine-tuned heads checkpoint + metadata
  {embedding_stem}_pred.hdf5        per-material projected tbmodels.Model
                                    (subspace-restricted to orbitals whose
                                    PREDICTED onsite diagonal lies inside
                                    the energy window).
  {embedding_stem}.basis.json       per-material basis-info JSON describing
                                    the projected subspace (orbital labels,
                                    per-atom positions, energy window, etc.)
"""

import os
import gc
import time
from typing import Tuple

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from .heads_only_model import load_heads_only_checkpoint
from .subspace_utils import (
    NeighBrs,
    Subspace_H_MSE_Loss,
    Subspace_EigLoss,
    Eigenvalue_Only_Loss,
    build_subspace_active_mask,
    write_subspace_basis_file,
    make_eigenvalue_only_data,        # re-exported for customer convenience,
    norb_of, orbital_flags, NUM_ELEMENTS,
)
from .hr_export import build_hr_model_fast, write_hr_output


# The MACE-compatible HeadsOnly checkpoint bundled with the package. Used as
# the default starting checkpoint for `subspace_projection` so customers don't
# have to source a HeadsOnly.pth themselves. Built from the production
# WanE3MACE checkpoint via `API/make_heads_only.py`; the older `HeadsOnly.pth`
# at the repo root is from the retired WanE3Lite backbone and IS NOT
# compatible with embeddings the API now returns.
_DEFAULT_HEADS_CHECKPOINT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "HeadsOnly_MACE.pth",
)
# INV-backbone counterpart (built from the V2.0 INV checkpoint). Which default
# applies is decided PER RUN from the embeddings' graph format — see
# default_heads_checkpoint_for().
_DEFAULT_HEADS_CHECKPOINT_INV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "HeadsOnly_INV.pth",
)
_DEFAULT_HEADS_CHECKPOINT_V4 = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "HeadsOnly_V4.pth")
_DEFAULT_HEADS_CHECKPOINT_V41 = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "HeadsOnly_V41.pth")
_DEFAULT_HEADS_CHECKPOINT_V5 = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "HeadsOnly_Tailwater.pth")   # heads of the current model (identifier SANJUAN)


def data_family_of(gdata):
    """Backbone family implied by the graph itself::

      "V5"     — current model: the graph carries the server's `backbone_family` stamp "V5" (its embeddings look like
                 V4.1's otherwise: 26 flags + edge_feat_rev); any stamp the server sets wins;
      "V4.1"   — 26 flags AND reversed-bond embeddings (`edge_feat_rev`);
      "V4"     — 26 orbital-flag columns (the enlarged s,p,d,s',p' basis);
      "INV"    — 18 flags AND distance-canonical (carries R_table, V2.0 API);
      "legacy" — otherwise.

    The width test comes FIRST: a V4 graph is also distance-canonical, so
    checking R_table alone would mis-file it as INV and load 18-slot heads.
    Heads are only valid against the family whose embeddings trained them,
    and the API enforces the same stamp server-side."""
    nf = getattr(gdata, "node_features", None)
    if nf is None:
        # Every graph of every family carries node_features (109 element columns
        # + the orbital flags). An object without them is not a graph, and
        # falling through to "legacy" would hand back legacy heads for, say,
        # `data_family_of("V4")` or a path string — silently, and a head from
        # the wrong backbone is wrong by tens of eV (the 0.9.7 incident), so
        # this refuses instead of guessing.
        raise TypeError(
            "data_family_of() needs a graph carrying `node_features` (a PyG "
            f"Data from the API or a fine-tune bundle), got {type(gdata).__name__}. "
            "To pick a head by name use the HeadsOnly*/HeadsOnlyV4 classes directly.")
    stamp = getattr(gdata, "backbone_family", None)
    if isinstance(stamp, str) and stamp.upper() in ("V5", "V4.1", "V4"):
        return stamp.upper()
    if (int(nf.shape[1]) - NUM_ELEMENTS) == 26:
        return "V4.1" if getattr(gdata, "edge_feat_rev", None) is not None else "V4"
    return "INV" if getattr(gdata, "R_table", None) is not None else "legacy"


def default_heads_checkpoint_for(gdata):
    fam = data_family_of(gdata)
    if fam == "V5":
        return _DEFAULT_HEADS_CHECKPOINT_V5
    if fam == "V4.1":
        return _DEFAULT_HEADS_CHECKPOINT_V41
    if fam == "V4":
        return _DEFAULT_HEADS_CHECKPOINT_V4
    return (_DEFAULT_HEADS_CHECKPOINT_INV if fam == "INV"
            else _DEFAULT_HEADS_CHECKPOINT)


# =====================================================
# INTERNAL HELPERS
# =====================================================

def _load_payload(path: str):
    """Normalize a .pt embedding file into (list_of_Data, raw_payload).

    Two on-disk formats are supported:
      * dict with keys {"data", "LM", "atoms", "irreps_in"} — the
        per-material format the API endpoint
        /upload_structure_and_download_embeddings/ produces.
      * list of PyG Data objects — the multi-material format
        extract_embeddings.py writes per shard.

    The raw payload is returned alongside the dataset so callers that
    need the per-material LM / atoms metadata (e.g. for the final TB
    model build) can pull it from the dict version.
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "data" in payload:
        return [payload["data"]], payload
    if isinstance(payload, list):
        return payload, None
    return [payload], None


def _full_h_mse(gdata, edge_pred, onsite_pred):
    """Plain H MSE across all orbitals — same form as train_wider.py."""
    is_self_loop = (gdata.edge_vectors.norm(dim=-1) == 0)
    weights = torch.sign(torch.abs(gdata.edge_vectors.norm(dim=1))).view(-1, 1, 1, 1)
    target = gdata.edge_targets[:, 0, :, :, :]
    loss_edge   = ((weights * (edge_pred - target)) ** 2).sum()
    loss_onsite = ((onsite_pred - target[is_self_loop]) ** 2).sum()
    return (loss_onsite + 10.0 * loss_edge) / gdata.node_features.shape[0]


def _build_kgrid(kgrid_n: int) -> torch.Tensor:
    """N^3 cubic k-grid in fractional coordinates, used by the subspace
    eigenvalue loss."""
    _kvals = torch.arange(kgrid_n, dtype=torch.float32) / kgrid_n
    kx, ky, kz = torch.meshgrid(_kvals, _kvals, _kvals, indexing="ij")
    return torch.stack([kx, ky, kz], dim=-1).reshape(-1, 3)


def _band_weighted_subspace(shr, node_features, e_lo, e_hi, kgrid):
    """Choose the downfold subspace by *band character*, not onsite energy.

    For each k in `kgrid`, diagonalize the TARGET H(k) (the sparse `.npz`)
    and accumulate, per Wannier orbital, its weight in the in-window
    eigenvectors: w[g] += sum_{n in [e_lo,e_hi]} |<g|psi_nk>|^2. Keep the
    top `n_keep` orbitals, where `n_keep` is the largest number of
    in-window bands over the grid — i.e. exactly enough orbitals to
    represent the sector. Selecting by onsite energy (the old export) keeps
    the orbitals whose *site energy* sits in the window; that misses
    orbitals with out-of-window onsite that nonetheless carry the
    in-window bands via hybridization (e.g. metal-d weight in an O-2p
    valence sector), so the downfolded bands come out wrong. Band weight
    picks the orbitals the bands actually live on.

    Returns
    -------
    active   : BoolTensor [N, 18]     — retained-orbital mask
    mapping  : LongTensor [N, 18]     — subspace index or -1
    num_sub  : int                    — number of retained orbitals
    n_keep   : int                    — max in-window band count (== target)
    """
    from .subspace_utils import _build_full_orbital_mapping

    full_map, num_wann = _build_full_orbital_mapping(node_features)
    w = np.zeros(num_wann)
    n_keep = 0
    for k in kgrid:
        H = shr.Hk(np.asarray(k, float)).toarray()
        H = 0.5 * (H + H.conj().T)
        ev, vec = np.linalg.eigh(H)
        insel = (ev >= e_lo) & (ev <= e_hi)
        n_keep = max(n_keep, int(insel.sum()))
        if insel.any():
            w += (np.abs(vec[:, insel]) ** 2).sum(axis=1)

    _W = norb_of(node_features)        # 18 (legacy/INV) or 26 (V4 enlarged)
    active = torch.zeros(node_features.shape[0], _W, dtype=torch.bool)
    if n_keep == 0:
        mapping = torch.full((node_features.shape[0], _W), -1, dtype=torch.long)
        return active, mapping, 0, 0

    # Invert the (atom, orbital) -> global-index map, then take orbitals in
    # descending band weight until n_keep structurally-present ones are kept.
    g2ao = {}
    for a in range(node_features.shape[0]):
        for o in range(_W):
            g = int(full_map[a, o])
            if g >= 0:
                g2ao[g] = (a, o)
    structural = (orbital_flags(node_features) == 1)
    kept = 0
    for g in np.argsort(-w):
        if kept >= n_keep:
            break
        ao = g2ao.get(int(g))
        if ao is None:
            continue
        a, o = ao
        if bool(structural[a, o]):
            active[a, o] = True
            kept += 1

    mapping = torch.full((node_features.shape[0], _W), -1, dtype=torch.long)
    num_sub = int(active.sum().item())
    if num_sub > 0:
        mapping[active] = torch.arange(num_sub)
    return active, mapping, num_sub, n_keep


# =====================================================
# PUBLIC API
# =====================================================

def subspace_projection(
    start_lr: float,
    end_lr: float,
    num_epochs: int,
    energy_range: Tuple[float, float],
    decay_sigma: float,
    device,
    save_path: str,
    embed_path: str,
    graph_output_path: str = None,
    loss_mode: str = "subspace",
    *,
    hr_npz_path: str = None,
    heads_checkpoint: str = None,
    kgrid_n: int = 4,
    h_mse_weight: float = 0.001,
    eig_weight: float = 1.0,
    symmetrize_targets: bool = True,
    stage1="auto",
) -> str:
    """Fine-tune the heads to project a single material into an energy subspace.

    Single-material workflow. The customer hits the API twice for the
    same structure:

      * /upload_structure_and_download_embeddings/ -> `embed_path`     (.pt)
            backbone features f_out / edge_feat + structural metadata
      * /upload_structure_and_download_graph_output/ -> `graph_output_path` (.pt)
            full predicted Hamiltonian (edge_pred / onsite_pred) +
            structural metadata

    The graph-output predictions are attached to the embedding's PyG
    Data object as `edge_targets` — i.e. the model's pre-fine-tune
    output is the "ground truth" the subspace fine-tune fits against.
    This is the self-distillation downfolding setup: the trained model
    predicts a full Hamiltonian, and the heads are refined so the
    SUBSPACE-restricted Hamiltonian reproduces the in-window eigenvalues
    of that full Hamiltonian as accurately as possible.

    The LR is cosine-annealed from `start_lr` down to `end_lr` over
    `num_epochs` epochs. After every epoch the mean eigenvalue loss for
    the (single) material is printed.

    Outputs written to `save_path`::

      HeadsFT_final.pth              fine-tuned heads weights + metadata
      {stem}_pred.hdf5               projected tbmodels.Model with one band
                                     per retained orbital. On the npz path
                                     the retained set is chosen by band
                                     character (weight in the in-window
                                     bands) and is the same subspace the
                                     loss trained on; on the dense path it
                                     is the onsite-in-window subspace.
      {stem}.basis.json              basis-info file mapping subspace
                                     indices to (atom, spatial, spin)
                                     labels.

    where `{stem}` is the basename of `embed_path` without extension — for
    the standard `project=True` bundle that is `embeddings`, so the file is
    `embeddings_pred.hdf5`.

    Parameters
    ----------
    start_lr           : initial LR for AdamW.
    end_lr             : minimum LR at the end of cosine decay.
    num_epochs         : number of training epochs.
    energy_range       : (e_lo, e_hi) tuple, eV, relative to E_F = 0.
    decay_sigma        : Gaussian sigma for eigenvalue weights around
                         the window center.
    device             : torch.device or str.
    save_path          : output directory (created if missing).
    embed_path         : path to ONE .pt embedding file (API-format
                         dict with `data`, `LM`, `atoms`, `irreps_in`).
    graph_output_path  : path to ONE .pt graph-output file (API-format
                         dict with `edge_pred`, `onsite_pred`, `data`,
                         `LM`, `atoms`). This is the FULL model output
                         that the projection refines toward. Provide EITHER
                         this OR `hr_npz_path` (not both). Optional now that
                         the sparse `.npz` target is supported.
    loss_mode          : "subspace" (default) | "full" | "eig_only".
                         Ignored / forced to "eig_only" when `hr_npz_path`
                         is used (the `.npz` carries eigenvalues, not the
                         dense target Hamiltonian the H-MSE term needs).
    hr_npz_path        : (keyword-only) path to the sparse
                         `wannier90_hr.npz` produced by the optimized API
                         (the `project=True` bundle under `output_format`
                         "auto"/"sparse", or any `tw_api_call` "npz" result).
                         Its in-window eigenvalues become the downfolding
                         target — the whole `project` workflow then needs
                         only `embeddings.pt` + the `.npz`, no dense
                         graph_output.pt / HDF5. Mutually exclusive with
                         `graph_output_path`.
    heads_checkpoint   : starting HeadsOnly checkpoint (path to a .pth).
                         Defaults to the MACE-compatible `HeadsOnly_MACE.pth`
                         that ships inside the installed package, so you don't
                         need to supply one for the standard workflow. Pass an
                         explicit path only if you're starting from a
                         custom-fine-tuned heads checkpoint.
    stage1             : (keyword-only) the built-in long-range shift of the current model as a
                         fixed layer after the heads (tailwater.stage1_layer):
                         the heads are trained with H = H_heads + U in the loop,
                         the same H the API returns for the fine-tuned head.
                         "auto" (default) uses the lr_heads.npz next to the
                         embeddings / target (fetch the bundle with
                         return_long_range=true) and refuses a target that
                         contains a non-negligible long-range shift without it;
                         a path uses that file; False trains the heads alone.

    Returns
    -------
    str   path to the saved HeadsFT_final.pth checkpoint.
    """
    e_lo, e_hi = float(energy_range[0]), float(energy_range[1])

    os.makedirs(save_path, exist_ok=True)
    device = torch.device(device) if isinstance(device, str) else device

    # =====================================================
    # LOAD EMBEDDING + GRAPH-OUTPUT PAYLOADS
    # =====================================================
    # Two mutually-exclusive target sources (validated first — this is an
    # argument-combination error, independent of whether any file exists):
    #   * graph_output_path — the dense graph_output.pt (edge_pred/onsite_pred);
    #     enables the full self-distillation setup (H-MSE + eigenvalue terms).
    #   * hr_npz_path        — the sparse wannier90_hr.npz from the optimized API
    #     / project bundle; carries only the Hamiltonian's eigenvalues, so it
    #     drives the eigenvalue-only downfolding loss.
    use_npz = hr_npz_path is not None
    if use_npz and graph_output_path is not None:
        raise ValueError(
            "Pass either graph_output_path (dense self-distillation target) or "
            "hr_npz_path (sparse .npz target), not both.")
    if not use_npz and graph_output_path is None:
        raise ValueError(
            "subspace_projection needs a target: pass graph_output_path "
            "(dense graph_output.pt) or hr_npz_path (the sparse "
            "wannier90_hr.npz from the optimized API / project bundle).")

    if not os.path.isfile(embed_path):
        raise FileNotFoundError(f"embed_path does not point to a file: {embed_path!r}")

    embed_pkg = torch.load(embed_path, map_location="cpu", weights_only=False)
    # The embedding payload is the API's dict-format. We need its `data`
    # (PyG Data with f_out / edge_feat) for the forward pass; LM and
    # atoms are needed for the final TB-model + basis export.
    if not (isinstance(embed_pkg, dict) and "data" in embed_pkg):
        raise ValueError(
            f"embed_path must point to a dict-format .pt file with a "
            f"`data` key (the format produced by the API's "
            f"/upload_structure_and_download_embeddings/ endpoint). "
            f"Got top-level type {type(embed_pkg).__name__}."
        )
    gdata = embed_pkg["data"]
    LM    = embed_pkg.get("LM")
    atoms = embed_pkg.get("atoms")
    # Built-in long-range shift (current model) as a fixed layer after the heads: HeadsOnlyV4.forward adds gdata.stage1_U, so the
    # trained, exported and served Hamiltonians are all H_heads + U.
    from .stage1_layer import resolve_stage1
    _U_s1 = resolve_stage1(gdata, stage1, hr_npz_path, embed_path, graph_output_path, atoms=atoms, LM=LM,
                           payload=embed_pkg)

    # Fixed downfold subspace (npz path only) — trained by the eig loss AND
    # exported, so train == export. None on the dense path.
    _sub_active = None
    _sub_mapping = None
    _num_sub = None

    if use_npz:
        # =====================================================
        # SPARSE .npz TARGET  (eigenvalue-only downfolding)
        # =====================================================
        if not os.path.isfile(hr_npz_path):
            raise FileNotFoundError(
                f"hr_npz_path does not point to a file: {hr_npz_path!r}")
        if loss_mode != "eig_only":
            print(f"[data] hr_npz_path target -> forcing loss_mode='eig_only' "
                  f"(was {loss_mode!r}); the .npz carries eigenvalues, not the "
                  f"dense target Hamiltonian the subspace H-MSE term needs).")
            loss_mode = "eig_only"
        from .sparse import SparseHR
        shr = SparseHR.load(hr_npz_path)
        _kv = _build_kgrid(kgrid_n)
        # SparseHR.Hk uses e^{+2*pi*i k.R} (tbmodels convention); the predicted
        # H(k) in Eigenvalue_Only_Loss uses e^{-2*pi*i k.R}. Evaluate the target
        # spectrum at -k so both reference the same convention at each k-label
        # (eig(H(k)) generally differs from eig(H(-k)) without inversion).
        target_full = shr.eigvals_grid((-_kv).numpy())
        make_eigenvalue_only_data(gdata, _kv.numpy(), list(target_full), e_lo, e_hi)
        n_in = int(gdata.target_eigs_mask.sum().item())
        print(f"[data] {os.path.basename(embed_path)}  "
              f"atoms={gdata.node_features.shape[0]}, "
              f"edges={gdata.edge_index.shape[1]}")
        print(f"[data] sparse .npz target: num_wann={shr.num_wann}, "
              f"{_kv.shape[0]} k-points, {n_in} in-window target eigenvalues "
              f"(eigenvalue-only downfolding)")

        # Pick the retained-orbital subspace by BAND CHARACTER (weight in the
        # in-window eigenvectors), then train the DOWNFOLDED H(k) on exactly
        # those orbitals (train == export). This is what makes the exported
        # {stem}_pred.hdf5 reproduce the sector: fitting the full H(k) and
        # slicing it afterwards gives a great loss but wrong bands.
        _sub_active, _sub_mapping, _num_sub, _n_keep = _band_weighted_subspace(
            shr, gdata.node_features, e_lo, e_hi, _kv.numpy(),
        )
        print(f"[data] downfold subspace: {_num_sub} retained orbitals "
              f"(band-weighted; sector holds up to {_n_keep} in-window bands) "
              f"-> exported model has {_num_sub} bands")
    else:
        # =====================================================
        # DENSE graph_output.pt TARGET  (self-distillation)
        # =====================================================
        if not os.path.isfile(graph_output_path):
            raise FileNotFoundError(
                f"graph_output_path does not point to a file: {graph_output_path!r}")
        gout_pkg = torch.load(graph_output_path, map_location="cpu",
                              weights_only=False)
        if LM is None:
            LM = gout_pkg.get("LM")
        if atoms is None:
            atoms = gout_pkg.get("atoms")
        if not (isinstance(gout_pkg, dict)
                and "edge_pred" in gout_pkg and "onsite_pred" in gout_pkg):
            raise ValueError(
                "graph_output_path must point to a dict-format .pt file with "
                "`edge_pred` and `onsite_pred` keys (the format produced by "
                "the API's /upload_structure_and_download_graph_output/ "
                "endpoint)."
            )

        # Subspace_H_MSE_Loss and Subspace_EigLoss read gdata.edge_targets
        # to compute both the H MSE term and the FULL target H(k) that the
        # subspace prediction is compared against. We populate edge_targets
        # from the API's full graph output, with onsite_pred substituted
        # into self-loop slots (same convention as build_hr_model).
        _W = norb_of(gdata.node_features)
        edge_pred_full   = gout_pkg["edge_pred"  ].reshape(gdata.edge_index.shape[1],     _W, _W, 2)
        onsite_pred_full = gout_pkg["onsite_pred"].reshape(gdata.node_features.shape[0], _W, _W, 2)

        is_self_loop = (gdata.edge_vectors.norm(dim=-1) == 0)
        weights      = torch.sign(torch.abs(gdata.edge_vectors.norm(dim=1))).view(-1, 1, 1, 1)
        targets_inline = (weights * edge_pred_full).clone()
        targets_inline[is_self_loop] = onsite_pred_full
        if _U_s1 is not None:
            # graph_output is the raw head output; the served H (and the prediction, via the layer) carry U as well.
            _eye = torch.eye(_W, dtype=targets_inline.dtype)
            _st = targets_inline[is_self_loop]
            _st[..., 0] = _st[..., 0] + torch.as_tensor(_U_s1, dtype=targets_inline.dtype).view(-1, 1, 1) * _eye
            targets_inline[is_self_loop] = _st

        # Subspace losses expect edge_targets shape [num_edges, 1, 18, 18, 2]
        # (the leading 1 is a legacy K-axis they index with [:, 0, ...]).
        gdata.edge_targets = targets_inline.unsqueeze(1)

        print(f"[data] {os.path.basename(embed_path)}  "
              f"atoms={gdata.node_features.shape[0]}, "
              f"edges={gdata.edge_index.shape[1]}")
        print(f"[data] graph-output attached as edge_targets "
              f"(self-distillation downfolding)")

    if LM is None or atoms is None:
        raise ValueError(
            "Could not resolve `LM` and `atoms`; the embeddings-format .pt "
            "(embed_path) must contain those keys."
        )

    # =====================================================
    # LOAD HEADS + SETUP OPTIMIZER
    # =====================================================
    if heads_checkpoint is None:
        heads_checkpoint = default_heads_checkpoint_for(gdata)
        print(f"[model] using packaged HeadsOnly checkpoint: {heads_checkpoint}")
    model = load_heads_only_checkpoint(heads_checkpoint,
                                       map_location=device).to(device)
    # Stamp saved heads by the family of the DATA (what actually trains them),
    # not the init checkpoint — an init/data mismatch is warned, not fatal.
    _data_fam = data_family_of(gdata)
    if getattr(model, "backbone_family", "legacy") != _data_fam:
        print(f"[model] WARNING: init head family "
              f"({getattr(model, 'backbone_family', 'legacy')}) != embeddings "
              f"family ({_data_fam}); saved heads will be stamped {_data_fam}.")
    model.backbone_family = _data_fam
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[model] HeadsOnly loaded — {n_total:,} trainable params, "
          f"irreps_in={model.irreps_in}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=start_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max  = max(1, num_epochs),
        eta_min = end_lr,
    )

    KVECS = _build_kgrid(kgrid_n)

    # ---- Decide whether to Kramers-pair the target eigenvalues ----
    # Pair-averaging consecutive eigenvalues replaces the raw target
    # spectrum with its minimum-perturbation Kramers-paired version. We
    # only fire it when the crystal physically supports Kramers
    # everywhere — i.e. has spatial inversion (P) or a 2-fold rotation
    # around the c-axis. For non-PT / non-C2zT crystals (Rashba systems,
    # Weyl semimetals without inversion, polar crystals) the bands at
    # generic k have *physical* spin splittings and pair-averaging would
    # corrupt the target.
    apply_eig_symm = False
    if symmetrize_targets and loss_mode == "subspace":
        try:
            from .client import _has_kramers_symmetry  # type: ignore[attr-defined]
        except ImportError:
            _has_kramers_symmetry = None
        # Bundled helper might not be available in older SDKs — re-implement
        # the symmetry check inline using pymatgen.
        if _has_kramers_symmetry is None:
            from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
            from pymatgen.core.structure   import Structure as _Structure
            species = [a[0] for a in atoms]
            coords  = np.asarray([a[1] for a in atoms], dtype=float)
            struct  = _Structure(
                lattice               = np.asarray(LM),
                species               = species,
                coords                = coords,
                coords_are_cartesian  = True,
            )
            sga = SpacegroupAnalyzer(struct, symprec=1e-3)
            has_p   = False
            has_c2z = False
            for op in sga.get_symmetry_operations(cartesian=True):
                rot = op.rotation_matrix
                if np.allclose(rot, -np.eye(3), atol=1e-3):
                    has_p = True
                if np.allclose(rot, np.diag([-1.0, -1.0, 1.0]), atol=1e-3):
                    has_c2z = True
                if has_p and has_c2z:
                    break
            apply_eig_symm = has_p or has_c2z
            sg_str = f"{sga.get_space_group_symbol()} ({sga.get_space_group_number()})"
            print(f"[symm] {sg_str}: has_P={has_p}, has_C2z={has_c2z} "
                  f"-> symmetrize_targets={'ON' if apply_eig_symm else 'OFF'}")
        else:
            info = _has_kramers_symmetry(atoms, lattice=LM)
            apply_eig_symm = bool(info["kramers_applicable"])
            print(f"[symm] {info['space_group']} ({info['space_group_number']}): "
                  f"symmetrize_targets={'ON' if apply_eig_symm else 'OFF'}")

    # Move the (single) gdata to device once; reuse across all epochs.
    gdata = gdata.to(device)

    # =====================================================
    # TRAINING LOOP  (single material, one step per epoch)
    # =====================================================
    train_loss_history = []
    eig_loss_history   = []
    start_time = time.perf_counter()

    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        try:
            edge_pred, onsite_pred = model(gdata)
            _Wp = norb_of(gdata.node_features)
            edge_pred   = edge_pred.reshape(gdata.edge_index.shape[1], _Wp, _Wp, 2)
            onsite_pred = onsite_pred.reshape(gdata.node_features.shape[0], _Wp, _Wp, 2)

            if loss_mode == "subspace":
                hmse = Subspace_H_MSE_Loss(
                    gdata, edge_pred, onsite_pred, e_lo, e_hi,
                )
                eig = Subspace_EigLoss(
                    gdata, edge_pred, onsite_pred,
                    KVECS, NeighBrs, e_lo, e_hi,
                    decay_sigma=decay_sigma,
                    symmetrize_targets=apply_eig_symm,
                )
                loss      = h_mse_weight * hmse + eig_weight * eig
                eig_value = float(eig.item())
            elif loss_mode == "eig_only":
                # With a fixed downfold subspace (npz path) the loss trains
                # the DOWNFOLDED H(k) that gets exported (train == export).
                # Without one (BYO eigenvalues) it fits the full H(k).
                eig = Eigenvalue_Only_Loss(
                    gdata, edge_pred, onsite_pred,
                    e_lo, e_hi,
                    decay_sigma=decay_sigma,
                    subspace_mapping=_sub_mapping,
                    num_sub=_num_sub,
                )
                loss      = eig
                eig_value = float(eig.item())
            elif loss_mode == "full":
                loss      = _full_h_mse(gdata, edge_pred, onsite_pred)
                eig_value = float("nan")
            else:
                raise ValueError(
                    f"Unknown loss_mode={loss_mode!r}; "
                    f"expected 'subspace', 'eig_only', or 'full'."
                )

            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                loss_value = float(loss.item())
            else:
                # NaN/Inf — don't step, but advance the scheduler so the
                # cosine schedule still completes in the prescribed
                # num_epochs.
                print(f"  [warn] non-finite loss at epoch {epoch + 1}; skipping step")
                loss_value = float("nan")

        except torch.cuda.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            loss_value = float("nan")
            eig_value  = float("nan")

        scheduler.step()
        train_loss_history.append(loss_value)
        eig_loss_history.append(eig_value)

        lr_now = optimizer.param_groups[0]["lr"]
        if loss_mode in ("subspace", "eig_only"):
            print(f"Epoch {epoch + 1:>3d}/{num_epochs}  "
                  f"LR {lr_now:.3e}  "
                  f"Eig loss {eig_value:.6e}")
        else:
            # "full" mode has no separate eigenvalue loss; report the
            # H MSE in its place so the print line stays informative.
            print(f"Epoch {epoch + 1:>3d}/{num_epochs}  "
                  f"LR {lr_now:.3e}  "
                  f"H MSE {loss_value:.6e}  "
                  f"(loss_mode='full' has no eigenvalue term)")

    # =====================================================
    # SAVE FINE-TUNED HEADS CHECKPOINT
    # =====================================================
    heads_ft_path = os.path.join(save_path, "HeadsFT_final.pth")
    torch.save(
        {
            "heads_state_dict":   model.state_dict(),
            "irreps_in":          str(model.irreps_in),
            "backbone_family":    getattr(model, "backbone_family", "legacy"),
            "head_config":        (model.head_config() if hasattr(model, "head_config") else None),
            "loss_mode":          loss_mode,
            "trained_with_stage1": _U_s1 is not None,   # serve with the built-in long-range shift on (the default)
            "energy_range":       (e_lo, e_hi),
            "decay_sigma":        decay_sigma,
            "start_lr":           start_lr,
            "end_lr":             end_lr,
            "num_epochs":         num_epochs,
            "train_loss_history": train_loss_history,
            "eig_loss_history":   eig_loss_history,
        },
        heads_ft_path,
    )
    print(f"\n[save] HeadsFT checkpoint -> {heads_ft_path}")

    # =====================================================
    # BUILD PROJECTED SUBSPACE TB MODEL + BASIS JSON
    # =====================================================
    model.eval()
    with torch.no_grad():
        edge_pred, onsite_pred = model(gdata)
    _We = norb_of(gdata.node_features)
    edge_pred_r   = edge_pred.reshape(gdata.edge_index.shape[1], _We, _We, 2)
    onsite_pred_r = onsite_pred.reshape(gdata.node_features.shape[0], _We, _We, 2)

    # Subspace mask. On the npz path this is the SAME band-weighted mask the
    # eig loss trained on (train == export) — the whole point of the fix. On
    # the dense path it falls back to the onsite-window mask.
    if _sub_active is not None:
        active = _sub_active.to(gdata.node_features.device)
    else:
        active = build_subspace_active_mask(
            gdata.node_features, onsite_pred_r, e_lo, e_hi,
        )

    # Stamp the subspace mask into a clone of gdata.node_features so
    # build_hr_model_fast restricts the TB model to subspace orbitals.
    gdata_sub = gdata.clone()
    gdata_sub.node_features = gdata.node_features.clone()
    gdata_sub.node_features[:, NUM_ELEMENTS:NUM_ELEMENTS + _We] = active.float()

    hr_model = build_hr_model_fast(
        edge_pred   = edge_pred_r,
        onsite_pred = onsite_pred_r,
        gdata       = gdata_sub,
        LM          = LM,
        atoms       = atoms,
    )

    stem       = os.path.splitext(os.path.basename(embed_path))[0]
    hr_path    = os.path.join(save_path, f"{stem}_pred.hdf5")
    basis_path = os.path.join(save_path, f"{stem}.basis.json")

    write_hr_output(hr_model, hr_path, fmt="hdf5")

    # Predicted onsite diagonal per (atom, orbital) — feeds the
    # `onsite_energy_eV` field in the basis JSON.
    pred_diag = onsite_pred_r[:, :, :, 0].detach().cpu().numpy()
    diag_grid = np.stack(
        [np.diag(pred_diag[i]) for i in range(pred_diag.shape[0])],
        axis=0,
    )

    write_subspace_basis_file(
        out_path        = basis_path,
        active_mask     = active,
        atoms           = atoms,
        LM              = np.asarray(LM),
        energy_window   = (e_lo, e_hi),
        onsite_energies = diag_grid,
        extra_metadata  = {
            "loss_mode":          loss_mode,
            "decay_sigma":        decay_sigma,
            "heads_checkpoint":   os.path.basename(heads_ft_path),
            "source_embedding":   os.path.basename(embed_path),
            "source_target":      (os.path.basename(hr_npz_path) if use_npz
                                   else os.path.basename(graph_output_path)),
        },
    )

    print(f"[save] projected hr-model -> {hr_path}")
    print(f"[save] basis info         -> {basis_path}")

    elapsed = time.perf_counter() - start_time
    print(f"\nTotal fine-tune + export time: {elapsed:.1f}s")
    return heads_ft_path


# =====================================================
# STAND-ALONE SCRIPT ENTRY POINT
# =====================================================
# Running `python finetune_heads.py` directly executes the function
# with the same defaults the legacy script used. Customers who want a
# library-only API can ignore this and call `subspace_projection`
# directly from their own code.

if __name__ == "__main__":
    HEADS_CHECKPOINT  = "customer_package/HeadsOnly.pth"
    EMBED_PATH        = "customer_package/embeddings.pt"
    GRAPH_OUTPUT_PATH = "customer_package/graph_output.pt"
    SAVE_PATH         = "customer_finetune_out"

    E_LO, E_HI  = -2.0, +2.0
    DECAY_SIGMA = (E_HI - E_LO) / 4.0

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    subspace_projection(
        start_lr          = 5e-5,
        end_lr            = 5e-7,
        num_epochs        = 20,
        energy_range      = (E_LO, E_HI),
        decay_sigma       = DECAY_SIGMA,
        device            = DEVICE,
        save_path         = SAVE_PATH,
        embed_path        = EMBED_PATH,
        graph_output_path = GRAPH_OUTPUT_PATH,
        loss_mode         = "subspace",
        heads_checkpoint  = HEADS_CHECKPOINT,
    )


# -------- Bring your own targets --------
#
# To fit your OWN Hamiltonian instead of the API's prediction, save it as
# a wannier90_hr.npz in the SparseHR format and pass it as `hr_npz_path`.
# To fit your own DFT band-structure eigenvalues directly (no Hamiltonian
# needed), use loss_mode="eig_only" with make_eigenvalue_only_data, below.
#
# -------- Eigenvalue-only mode --------
#
# If the customer only has DFT band-structure data (eigenvalues at a
# set of k-points) and NO Hamiltonian targets, attach them once and
# then call subspace_projection with loss_mode="eig_only":
#
#   from subspace_utils import make_eigenvalue_only_data
#   pkg = torch.load("./embeddings.pt", weights_only=False)
#   make_eigenvalue_only_data(
#       pkg["data"], my_dft_kpts, my_dft_eigs_per_k,
#       e_lo=-2.0, e_hi=2.0,
#   )
#   torch.save(pkg, "./embeddings.pt")
#
# Each material's subspace size at each k is then implicitly the number
# of provided in-window eigenvalues at that k — the loss picks exactly
# that many predicted bands (the ones closest to the window center)
# and matches them to the targets. No orbital mask needed.
