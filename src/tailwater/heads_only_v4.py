"""heads_only_v4.py — customer-facing HeadsOnly model for the V4 (26-slot)
enlarged-basis backbone.

The V4 heads are the V3/INV heads PLUS an additive extension:

    lin2      + C_mat_legacy   ->  the 324 legacy (s,p,d <-> s,p,d) coefficient
                                   rows, byte-identical layout to the 18-slot
                                   heads, embedded in the top-left 18x18;
    lin2_ext  + C_mat_new      ->  the 352 rows touching the added s'/p' shells,
                                   zero-initialised.

INVARIANT: `lin2` travels with `C_mat_legacy`, and `lin2_ext` with `C_mat_new`.
A served checkpoint's C_mat_legacy is its OWN padded basis, which can differ
from a locally rebuilt one — so the buffers must be loaded FROM the checkpoint,
never silently regenerated. `load_heads_only_checkpoint` therefore warns if a
V4 checkpoint omits them.

This module is separate from heads_only_model.py so the 18-slot path is
completely untouched; the loader dispatches on the checkpoint's
`backbone_family` / `wann_dim` stamp.

V4.1 uses the same head class on different embeddings. It was trained with the
bond-orientation average H_ij(R) = 1/2 [f(i->j, r) + f(j->i, -r)^dagger], so its
embeddings carry `edge_feat_rev` next to `edge_feat` and `HeadsOnlyV4.forward`
applies the same average. The forward orientation alone is not a prediction of H.
"""
import math

import torch
import torch.nn.functional as F
from e3nn import o3, nn as enn

# V4 enlarged basis: s, p, d, s', p'. The old 18 slots are the exact PREFIX.
BASIS_SHELLS = [(0, 1), (1, -1), (2, 1), (0, 1), (1, -1)]   # (l, parity)
N_SPATIAL    = sum(2 * l + 1 for l, _ in BASIS_SHELLS)       # 13
WANN_DIM     = 2 * N_SPATIAL                                 # 26
LEGACY_WANN  = 18


class CovariantOnsiteHead(torch.nn.Module):
    def __init__(self, irreps_in: o3.Irreps, parity_fixed: bool = False, axis_fixed: bool = False):
        super().__init__()
        C_leg, leg_str, C_new, new_str = self._build_block_basis()
        self.legacy_irreps = o3.Irreps(leg_str).simplify()
        self.new_irreps    = o3.Irreps(new_str).simplify()
        self.register_buffer("C_mat_legacy", C_leg)
        self.register_buffer("C_mat_new",    C_new)

        U_T_2x2 = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.complex64)
        U_T_blk = torch.block_diag(*[U_T_2x2 for _ in range(N_SPATIAL)])
        self.register_buffer("U_T_blk", U_T_blk)

        irreps_scalars = o3.Irreps("64x0e")
        irreps_gated = o3.Irreps(
            "64x0o + 32x1o + 32x1e + 25x2o + 25x2e + "
            "18x3o + 18x3e + 9x4o + 9x4e + 4x5o + 4x5e"
        )
        irreps_gates = o3.Irreps("240x0e")

        self.gate = enn.Gate(
            irreps_scalars, [F.silu],
            irreps_gates,   [torch.sigmoid],
            irreps_gated,
        )
        # parity_fixed (backbones trained after the 2026-10-27 Gate-order fix): lin1 writes in the Gate's own sorted
        # input layout. The legacy layout feeds 64 even scalars into odd channels; the two hold the same number of
        # weights, so loading a parity-fixed head into the legacy layout does NOT fail -- it is silently wrong.
        self.parity_fixed = bool(parity_fixed)
        self.lin1 = (o3.Linear(irreps_in, self.gate.irreps_in) if parity_fixed
                     else o3.Linear(irreps_in, irreps_scalars + irreps_gates + irreps_gated))
        # axis_fixed: H -> Pi^dagger H Pi (Wannier90 orbital frame); Pi is loaded from the checkpoint's own buffer
        self.axis_fixed = bool(axis_fixed)
        if axis_fixed:
            self.register_buffer("Pi_axis", torch.eye(WANN_DIM, dtype=torch.complex64))
        # lin2 reads out the legacy (s,p,d <-> s,p,d) coefficient rows with
        # V3's EXACT irreps layout (verbatim V3 checkpoint copy); lin2_ext
        # reads out the rows touching the added s'/p' shells and starts at
        # zero, so a warmstarted V4 begins as an exact V3 clone.
        self.lin2 = o3.Linear(self.gate.irreps_out,
                              self.legacy_irreps + self.legacy_irreps)
        self.lin2_ext = o3.Linear(self.gate.irreps_out,
                                  self.new_irreps + self.new_irreps)
        with torch.no_grad():
            self.lin2_ext.weight.zero_()

    @staticmethod
    def _build_block_basis():
        """Partitioned CG basis for the WANN_DIM x WANN_DIM spinful block
        over BASIS_SHELLS (V4: s, p, d, s', p').

        Returns (C_legacy, legacy_irreps_str, C_new, new_irreps_str):
          * C_legacy — rows whose bra AND ket shells are both in the old
            s,p,d set, in EXACTLY V3's row order, embedded in the top-left
            18x18 of the 26x26 block. legacy_irreps_str is built the same
            way V3 built total_irreps_str, so `lin2` has the identical
            e3nn layout and a V3 checkpoint copies in verbatim.
          * C_new — every row involving an added shell (s'/p'), read out
            by the zero-initialized `lin2_ext`. A freshly warmstarted V4
            therefore predicts exactly the V3 block plus zeros in the
            added rows/columns.
        """
        basis = BASIS_SHELLS
        nspat = N_SPATIAL
        norb  = WANN_DIM
        n_legacy_shells = 3                       # s, p, d prefix

        # Spatial CG entries over ALL shell pairs, tagged legacy/new.
        # Legacy pairs appear in the same nested order V3's 3x3 loop used,
        # so the filtered legacy sub-list reproduces V3's entry order.
        spatial_entries = []   # (irrep_str, L, parity, legacy, C[dim_L, nspat, nspat])
        row_start = 0
        for i1_, (l1, p1) in enumerate(basis):
            dim1 = 2 * l1 + 1
            col_start = 0
            for i2_, (l2, p2) in enumerate(basis):
                dim2 = 2 * l2 + 1
                legacy = (i1_ < n_legacy_shells) and (i2_ < n_legacy_shells)
                for L in range(abs(l1 - l2), l1 + l2 + 1):
                    p_out = p1 * p2
                    par = "e" if p_out == 1 else "o"
                    w3j = o3.wigner_3j(l1, l2, L)
                    cg  = w3j * math.sqrt(2 * L + 1)
                    dim_L = 2 * L + 1
                    C_rows = torch.zeros(dim_L, nspat, nspat)
                    C_rows[:, row_start:row_start + dim1,
                              col_start:col_start + dim2] = cg.permute(2, 0, 1)
                    spatial_entries.append((f"1x{L}{par}", L, p_out, legacy, C_rows))
                col_start += dim2
            row_start += dim1

        # Wannier90 canonical per-shell permutation (e3nn m-order -> w90):
        # s: identity; p: (y,z,x) -> (z,x,y); d: -> (z2, xz, yz, x2-y2, xy).
        rel = {0: [0], 1: [1, 2, 0], 2: [2, 3, 1, 4, 0]}
        perm, off = [], 0
        for l, _ in basis:
            perm += [off + r for r in rel[l]]
            off += 2 * l + 1
        perm = torch.tensor(perm)
        spatial_entries = [(s_, L, p, leg, C[:, perm, :][:, :, perm])
                           for (s_, L, p, leg, C) in spatial_entries]

        sigma_y = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex64)
        sigma_z = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex64)
        sigma_x = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64)
        sigma_e3nn = torch.stack([sigma_y, sigma_z, sigma_x])
        I_mat = torch.eye(2, dtype=torch.complex64)

        def spinor(spat_mat, spin_mat):
            return torch.einsum('ij, ab -> iajb', spat_mat.to(torch.complex64),
                                spin_mat).reshape(norb, norb)

        def build_partition(entries):
            """[identity-spin rows in entry order] + [sigma rows in entry
            order] — the same I-then-sigma layout V3 used, per partition."""
            irreps_str_parts, C_rows_I = [], []
            for irrep_str, L, p, _leg, C in entries:
                irreps_str_parts.append(irrep_str)
                for m in range(C.shape[0]):
                    C_rows_I.append(spinor(C[m], I_mat))
            irreps_str = "+".join(irreps_str_parts)
            C_rows_sig = []
            for irrep_str, L1, p1, _leg, C in entries:
                dim1 = 2 * L1 + 1
                for L_out in range(abs(L1 - 1), L1 + 1 + 1):
                    p_out = p1 * 1
                    par = "e" if p_out == 1 else "o"
                    irreps_str += f"+ 1x{L_out}{par}"
                    w3j = o3.wigner_3j(L1, 1, L_out)
                    cg  = (w3j * math.sqrt(2 * L_out + 1)).permute(2, 0, 1)
                    for m_out in range(2 * L_out + 1):
                        mat = torch.zeros(norb, norb, dtype=torch.complex64)
                        for m1 in range(dim1):
                            for m_spin in range(3):
                                c_val = cg[m_out, m1, m_spin]
                                if abs(c_val) > 1e-7:
                                    mat += c_val * spinor(C[m1],
                                                          sigma_e3nn[m_spin])
                        C_rows_sig.append(mat)
            C_all = torch.stack(C_rows_I + C_rows_sig, dim=0)
            return C_all, irreps_str

        C_legacy, legacy_str = build_partition(
            [e for e in spatial_entries if e[3]])
        C_new, new_str = build_partition(
            [e for e in spatial_entries if not e[3]])
        return C_legacy, legacy_str, C_new, new_str

    def forward(self, f_in: torch.Tensor) -> torch.Tensor:
        x = self.lin1(f_in)
        x = self.gate(x)
        c_leg = self.lin2(x)
        c_new = self.lin2_ext(x)
        n_l = c_leg.shape[-1] // 2
        n_n = c_new.shape[-1] // 2
        c_leg_c = (c_leg[:, :n_l].to(torch.complex64)
                   + 1j * c_leg[:, n_l:].to(torch.complex64))
        c_new_c = (c_new[:, :n_n].to(torch.complex64)
                   + 1j * c_new[:, n_n:].to(torch.complex64))
        H_c = (torch.einsum('n k, k i j -> n i j', c_leg_c, self.C_mat_legacy)
               + torch.einsum('n k, k i j -> n i j', c_new_c, self.C_mat_new))
        if self.axis_fixed:
            H_c = self.Pi_axis.conj().transpose(-1, -2) @ H_c @ self.Pi_axis

        # TR projection.
        H_TR = torch.matmul(self.U_T_blk,
                            torch.matmul(torch.conj(H_c), -self.U_T_blk))
        H_c = 0.5 * (H_c + H_TR)
        # Hermiticity (onsite only).
        H_c = 0.5 * (H_c + torch.conj(H_c).transpose(-1, -2))
        return torch.stack([H_c.real, H_c.imag], dim=-1)


class CovariantEdgeHead(torch.nn.Module):
    def __init__(self, irreps_in: o3.Irreps, parity_fixed: bool = False, axis_fixed: bool = False):
        super().__init__()
        C_leg, leg_str, C_new, new_str = CovariantOnsiteHead._build_block_basis()
        self.legacy_irreps = o3.Irreps(leg_str).simplify()
        self.new_irreps    = o3.Irreps(new_str).simplify()
        self.register_buffer("C_mat_legacy", C_leg)
        self.register_buffer("C_mat_new",    C_new)

        U_T_2x2 = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.complex64)
        U_T_blk = torch.block_diag(*[U_T_2x2 for _ in range(N_SPATIAL)])
        self.register_buffer("U_T_blk", U_T_blk)

        irreps_scalars = o3.Irreps("64x0e")
        irreps_gated = o3.Irreps(
            "64x0o + 32x1o + 32x1e + 25x2o + 25x2e + "
            "18x3o + 18x3e + 9x4o + 9x4e + 4x5o + 4x5e"
        )
        irreps_gates = o3.Irreps("240x0e")

        self.gate = enn.Gate(
            irreps_scalars, [F.silu],
            irreps_gates,   [torch.sigmoid],
            irreps_gated,
        )
        # parity_fixed (backbones trained after the 2026-10-27 Gate-order fix): lin1 writes in the Gate's own sorted
        # input layout. The legacy layout feeds 64 even scalars into odd channels; the two hold the same number of
        # weights, so loading a parity-fixed head into the legacy layout does NOT fail -- it is silently wrong.
        self.parity_fixed = bool(parity_fixed)
        self.lin1 = (o3.Linear(irreps_in, self.gate.irreps_in) if parity_fixed
                     else o3.Linear(irreps_in, irreps_scalars + irreps_gates + irreps_gated))
        # axis_fixed: H -> Pi^dagger H Pi (Wannier90 orbital frame); Pi is loaded from the checkpoint's own buffer
        self.axis_fixed = bool(axis_fixed)
        if axis_fixed:
            self.register_buffer("Pi_axis", torch.eye(WANN_DIM, dtype=torch.complex64))
        # lin2 reads out the legacy (s,p,d <-> s,p,d) coefficient rows with
        # V3's EXACT irreps layout (verbatim V3 checkpoint copy); lin2_ext
        # reads out the rows touching the added s'/p' shells and starts at
        # zero, so a warmstarted V4 begins as an exact V3 clone.
        self.lin2 = o3.Linear(self.gate.irreps_out,
                              self.legacy_irreps + self.legacy_irreps)
        self.lin2_ext = o3.Linear(self.gate.irreps_out,
                                  self.new_irreps + self.new_irreps)
        with torch.no_grad():
            self.lin2_ext.weight.zero_()

    def forward(self, f_in: torch.Tensor) -> torch.Tensor:
        x = self.lin1(f_in)
        x = self.gate(x)
        c_leg = self.lin2(x)
        c_new = self.lin2_ext(x)
        n_l = c_leg.shape[-1] // 2
        n_n = c_new.shape[-1] // 2
        c_leg_c = (c_leg[:, :n_l].to(torch.complex64)
                   + 1j * c_leg[:, n_l:].to(torch.complex64))
        c_new_c = (c_new[:, :n_n].to(torch.complex64)
                   + 1j * c_new[:, n_n:].to(torch.complex64))
        H_c = (torch.einsum('n k, k i j -> n i j', c_leg_c, self.C_mat_legacy)
               + torch.einsum('n k, k i j -> n i j', c_new_c, self.C_mat_new))
        if self.axis_fixed:
            H_c = self.Pi_axis.conj().transpose(-1, -2) @ H_c @ self.Pi_axis

        # TR projection only (edge H(R) not generally Hermitian).
        H_TR = torch.matmul(self.U_T_blk,
                            torch.matmul(torch.conj(H_c), -self.U_T_blk))
        H_c = 0.5 * (H_c + H_TR)
        return torch.stack([H_c.real, H_c.imag], dim=-1)


# ============================================================
# WanE3MACE  (full model — drop-in replacement for WanE3Lite)
# ============================================================


class HeadsOnlyV4(torch.nn.Module):
    """V4 counterpart of HeadsOnly: consumes backbone embeddings, produces
    [*, 26, 26, 2] Hamiltonian blocks. Same forward contract as HeadsOnly so
    the fine-tune loops work unchanged."""

    WANN_DIM = WANN_DIM

    NUM_ELEMENTS = 109                         # element one-hot columns ahead of the orbital flags

    def __init__(self, irreps_in, parity_fixed=False, axis_fixed=False, s2_onsite=None, backbone=None):
        super().__init__()
        self.irreps_in = (o3.Irreps(irreps_in) if isinstance(irreps_in, str)
                          else irreps_in)
        self.CovariantOnsiteHead = CovariantOnsiteHead(irreps_in=self.irreps_in, parity_fixed=parity_fixed,
                                                       axis_fixed=axis_fixed)
        self.CovariantEdgeHead   = CovariantEdgeHead(irreps_in=self.irreps_in, parity_fixed=parity_fixed,
                                                     axis_fixed=axis_fixed)
        # s'-repaired backbones (e.g. one_c36re4 = V5): a per-element constant on the s' diagonal (slots 18, 19, real
        # part) of every atom whose s' flag is on. It lives outside the network, so the heads must add it to match the
        # backbone's Hamiltonian. {element index (0-based, structure_io order): eV}.
        self.s2_onsite = {int(k): float(v) for k, v in (s2_onsite or {}).items()}
        lut = torch.zeros(self.NUM_ELEMENTS)
        for z, v in self.s2_onsite.items():
            lut[z] = v
        self.register_buffer("s2_lut", lut, persistent=False)
        self.backbone = dict(backbone or {})

    def head_config(self):
        """Construction flags a saved head must carry to be rebuilt identically."""
        return dict(parity_fixed=bool(self.CovariantOnsiteHead.parity_fixed),
                    axis_fixed=bool(self.CovariantOnsiteHead.axis_fixed),
                    s2_onsite={str(k): v for k, v in self.s2_onsite.items()} or None,
                    backbone=self.backbone or None)

    def forward(self, data):
        if not hasattr(data, "f_out") or not hasattr(data, "edge_feat"):
            raise RuntimeError(
                "HeadsOnlyV4 requires data.f_out and data.edge_feat to be "
                "populated (run the backbone-side embedding extraction first).")
        if data.f_out.shape[-1] != self.irreps_in.dim:
            raise RuntimeError(
                f"Embedding dim {data.f_out.shape[-1]} != heads' irreps_in.dim "
                f"{self.irreps_in.dim}. The checkpoint was built for a backbone "
                f"with different irreps than the embeddings you're feeding in.")
        onsite_pred = self.CovariantOnsiteHead(data.f_out)
        if self.s2_onsite:
            nf = data.node_features
            z = nf[:, :self.NUM_ELEMENTS].argmax(1)
            shift = self.s2_lut.to(onsite_pred.device, onsite_pred.dtype)[z] * \
                (nf[:, self.NUM_ELEMENTS + 18] == 1).to(onsite_pred.dtype)
            add = torch.zeros_like(onsite_pred)
            add[:, 18, 18, 0] = shift
            add[:, 19, 19, 0] = shift
            onsite_pred = onsite_pred + add
        # Built-in long-range shift (current model): a fixed per-atom shift on every orbital of the atom, from the frozen backbone,
        # added after the heads exactly as the API / desktop app add it to any head (tailwater.stage1_layer). Present
        # only when a fine-tune attached it (gdata.stage1_U); fine-tuning then fits the heads with the long-range shift in the loop.
        U = getattr(data, "stage1_U", None)
        if U is not None:
            U = torch.as_tensor(U, dtype=onsite_pred.dtype, device=onsite_pred.device).reshape(-1)
            eye = torch.eye(onsite_pred.shape[1], dtype=onsite_pred.dtype, device=onsite_pred.device)
            add = torch.zeros_like(onsite_pred)
            add[..., 0] = U.view(-1, 1, 1) * eye
            onsite_pred = onsite_pred + add
        edge_pred   = self.CovariantEdgeHead(data.edge_feat)
        edge_feat_rev = getattr(data, "edge_feat_rev", None)
        if edge_feat_rev is not None:
            rev = self.CovariantEdgeHead(edge_feat_rev)
            rev_dag = torch.stack([rev[..., 0].transpose(1, 2),
                                   -rev[..., 1].transpose(1, 2)], dim=-1)
            is_self = (data.edge_vectors.norm(dim=1) == 0).view(-1, 1, 1, 1)
            edge_pred = torch.where(is_self, edge_pred, 0.5 * (edge_pred + rev_dag))
        return edge_pred, onsite_pred
