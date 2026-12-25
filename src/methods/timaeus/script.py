"""Standalone OpenProblems Viash method component: `timaeus`.

Drop-in component for `openproblems-bio/task_perturbation_prediction/src/methods/timaeus/`.
Reads ONLY `par["de_train"]` and `par["id_map"]` and writes `par["output"]` (`prediction.h5ad`).
Predicts missing compound x cell-type DE responses from observed source-lineage responses in
`de_train.h5ad` (with target cell-type identities given in `id_map.csv`), dynamically discovering
source and target cell types and gracefully falling back when optional layers (`t`, `logFC`,
`single_cell_obs`) are absent.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import math
import os
import struct
import time
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge
import torch
import torch.nn as nn
import torch.nn.functional as F

## VIASH START
par: dict[str, Any] = {
    "de_train": "resources/datasets/neurips-2023-data/de_train.h5ad",
    "id_map": "resources/datasets/neurips-2023-data/id_map.csv",
    "layer": "clipped_sign_log10_pval",
    "output": "output.h5ad",
    "output_model": None,
    "n_seeds": 5,
    "flow_weight": 0.45,
}
meta: dict[str, Any] = {
    "name": "timaeus",
    "resources_dir": ".",
}
## VIASH END


MASTER_SEED = 20261223


def derive_seed(master_seed: int, *parts: str | int) -> int:
    key = struct.pack(">Q", int(master_seed) & 0xFFFFFFFFFFFFFFFF)
    msg = "::".join(str(p) for p in parts).encode("utf-8")
    digest = hmac.new(key, msg, hashlib.sha256).digest()
    return struct.unpack(">I", digest[:4])[0]


def set_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) & 0xFFFFFFFF)


def de_to_t_score(de: np.ndarray) -> np.ndarray:
    arr = np.asarray(de, dtype=np.float64)
    p_val = np.power(10.0, -np.clip(np.abs(arr), 0.0, 15.0))
    z = -norm.ppf(np.clip(p_val / 2.0, 1e-180, 0.5)) * np.sign(arr)
    z[~np.isfinite(z)] = 0.0
    return z.astype(np.float32)


def t_score_to_de(t_score: np.ndarray, clip_val: float | None = 4.0) -> np.ndarray:
    arr = np.asarray(t_score, dtype=np.float64)
    p_val = np.clip(norm.cdf(-np.abs(arr)) * 2.0, 1e-180, 1.0)
    de = -np.log10(p_val) * np.sign(arr)
    de[~np.isfinite(de)] = 0.0
    if clip_val is not None:
        de = np.clip(de, -clip_val, clip_val)
    return de.astype(np.float64)


def soft_t(arr: np.ndarray, scale: float = 8.0) -> np.ndarray:
    return scale * np.arcsinh(np.asarray(arr, dtype=np.float64) / scale)


# ==============================================================================
# Operator 1: Wiener-Filtered Dual Biophysical & Pharmacological Operator (K=48)
# ==============================================================================


def run_wiener_dual_operator(
    obs: pd.DataFrame,
    raw_target_layer: np.ndarray,
    raw_t_layer: np.ndarray,
    raw_lfc_layer: np.ndarray,
    sc_obs: pd.DataFrame | None,
    id_map: pd.DataFrame,
    source_cts: list[str],
    target_cts: list[str],
    all_cts: list[str],
    clip_val: float | None,
) -> np.ndarray:
    raw_de = np.asarray(raw_target_layer, dtype=np.float64)
    t_mat = soft_t(raw_t_layer, 8.0)
    lfc_mat = np.asarray(raw_lfc_layer, dtype=np.float64)

    cnt = obs["cell_type"].value_counts().to_dict()
    rw = np.array([1.0 / math.sqrt(max(cnt.get(c, 1), 1)) for c in obs["cell_type"]], dtype=np.float64)
    pair = {(str(r["cell_type"]), str(r["sm_name"])): int(i) for i, r in obs.iterrows()}

    # Shared compounds observed across all cell types for unweighted shared-anchor
    # background offset estimation (de_train.h5ad stores precomputed compound-vs-DMSO DE statistics
    # rather than raw negative-control wells).
    ct_sm_sets = [set(obs.loc[obs["cell_type"] == c, "sm_name"]) for c in all_cts]
    shared = sorted(set.intersection(*ct_sm_sets))
    if len(shared) < 3:
        # Fallback if a dataset has non-overlapping cell types: use all compounds per cell type
        shared = sorted(obs["sm_name"].unique().tolist())

    def est_bg(mat: np.ndarray, anc_sms: list[str]) -> dict[str, np.ndarray]:
        out_bg: dict[str, np.ndarray] = {}
        for c in all_cts:
            c_sms = [s for s in anc_sms if (c, s) in pair]
            if not c_sms:
                c_sms = [str(s) for s in obs.loc[obs["cell_type"] == c, "sm_name"]]
            out_bg[c] = np.mean([mat[pair[(c, s)]] for s in c_sms], axis=0)
        return out_bg

    bg_de = est_bg(raw_de, shared)
    bg_t = est_bg(t_mat, shared)
    bg_lfc = est_bg(lfc_mat, shared)

    de_c = np.array([raw_de[i] - bg_de[obs.loc[i, "cell_type"]] for i in range(len(obs))])
    t_c = np.array([t_mat[i] - bg_t[obs.loc[i, "cell_type"]] for i in range(len(obs))])
    lfc_c = np.array([lfc_mat[i] - bg_lfc[obs.loc[i, "cell_type"]] for i in range(len(obs))])

    lfc_s = np.std(t_c) / (np.std(lfc_c) + 1e-6) * 0.40
    de_s = np.std(t_c) / (np.std(de_c) + 1e-6) * 0.80
    mv = np.vstack([t_c * rw[:, None], (de_c * de_s) * rw[:, None], (lfc_c * lfc_s) * rw[:, None]])
    _, sv, vt = np.linalg.svd(mv, full_matrices=False)
    ko = min(48, vt.shape[0] - 1)
    vk = vt[:ko]
    ww = (sv[:ko] ** 2) / (sv[:ko] ** 2 + np.median(sv[:ko] ** 2) * 0.55)

    zt_c, zde_c, zlfc_c = t_c @ vk.T, de_c @ vk.T, lfc_c @ vk.T

    # Source-lineage cell counts for statistical power scaling (strictly source_cts only)
    src_cell_totals: dict[str, float] = {sc: 1.0 for sc in source_cts}
    drug_src_counts: dict[str, float] = {}
    med_cnt = 1000.0
    if sc_obs is not None and len(sc_obs) > 0 and "cell_type" in sc_obs.columns and "sm_name" in sc_obs.columns:
        sc_src = sc_obs[sc_obs["cell_type"].astype(str).isin(source_cts)]
        if len(sc_src) > 0:
            ct_tot = sc_src.groupby("cell_type", observed=True).size().to_dict()
            for sc in source_cts:
                src_cell_totals[sc] = float(max(ct_tot.get(sc, 1), 1))
            drug_src_counts = {str(k): float(v) for k, v in sc_src.groupby("sm_name", observed=True).size().to_dict().items()}
            if drug_src_counts:
                med_cnt = float(np.median(list(drug_src_counts.values())))

    # SNR weights across source cell types proportional to sqrt(total cells in lineage)
    raw_snr_w = np.array([math.sqrt(src_cell_totals[sc]) for sc in source_cts], dtype=np.float64)
    raw_snr_w /= np.sum(raw_snr_w)

    def get_source_summary(sm: str, tgt_ct: str):
        avail = [(idx_s, sc) for idx_s, sc in enumerate(source_cts) if (sc, sm) in pair]
        if not avail:
            # Fallback to any available cell type for this compound
            any_cts = [c for c in all_cts if c != tgt_ct and (c, sm) in pair]
            rows_idx = [pair[(c, sm)] for c in any_cts]
            w_loc = np.ones(len(rows_idx)) / max(len(rows_idx), 1)
        else:
            rows_idx = [pair[(sc, sm)] for _, sc in avail]
            w_loc = np.array([raw_snr_w[idx_s] for idx_s, _ in avail], dtype=np.float64)
            w_loc /= np.sum(w_loc)

        zdet_w = w_loc @ np.vstack([zde_c[i] for i in rows_idx])
        zt_w = w_loc @ np.vstack([zt_c[i] for i in rows_idx])
        zlfc_w = w_loc @ np.vstack([zlfc_c[i] for i in rows_idx])
        dp_w = w_loc @ np.vstack([de_c[i] for i in rows_idx])

        rms_per = [float(np.sqrt(np.mean(de_c[i] ** 2))) for i in rows_idx]
        rms_w = float(np.dot(w_loc, rms_per))
        rms_max = float(np.max(rms_per))
        rms_min = float(np.min(rms_per))

        # Mean pairwise cosine concordance across observed source lineages
        if len(rows_idx) >= 2:
            c_vals = []
            for a_i in range(len(rows_idx)):
                for b_i in range(a_i + 1, len(rows_idx)):
                    va, vb = de_c[rows_idx[a_i]], de_c[rows_idx[b_i]]
                    dn = np.linalg.norm(va) * np.linalg.norm(vb)
                    c_vals.append(float(np.dot(va, vb) / dn) if dn > 1e-8 else 0.0)
            concord = float(np.mean(c_vals))
            zdiff = zde_c[rows_idx[0]] - zde_c[rows_idx[-1]]
        else:
            concord = 0.35
            zdiff = np.zeros(ko, dtype=np.float64)

        svr = float(np.sqrt(drug_src_counts.get(sm, med_cnt) / max(med_cnt, 1.0)))
        return zdet_w, zt_w, zlfc_w, zdiff, dp_w, rms_w, rms_max, rms_min, concord, svr

    db = 0.10
    kt = 5.5
    k_in = min(20, ko)
    k_p1 = min(36, ko)
    k_p2 = min(24, ko)

    out_p = np.zeros((len(id_map), raw_de.shape[1]), dtype=np.float64)
    for tgt_ct in target_cts:
        te_rows = np.flatnonzero((id_map["cell_type"].astype(str) == tgt_ct).values)
        if len(te_rows) == 0:
            continue
        tr_sms = [str(r["sm_name"]) for _, r in obs[obs["cell_type"] == tgt_ct].iterrows()]
        n_a = len(tr_sms)

        Xl, Yp, Yf, bd, ps, af = [], [], [], [], [], []
        for sm in tr_sms:
            zdet_w, zt_w, zlfc_w, zdiff, dp_w, rms_w, rms_max, rms_min, cc, svr = get_source_summary(sm, tgt_ct)
            zl = 0.55 * zdet_w + 0.45 * zt_w * 0.65
            d0 = (1.0 - db) * ((zl * ww) @ vk) + db * dp_w
            bd.append(d0)
            Yf.append(raw_de[pair[(tgt_ct, sm)]])
            Yp.append(de_c[pair[(tgt_ct, sm)]])
            Xl.append(
                np.concatenate([zdet_w[:k_in], zdiff[:k_in], zt_w[:12], zlfc_w[:10], [rms_max, rms_min, cc, svr]])
            )
            pv = np.concatenate([zdet_w[:k_p1], zt_w[:k_p2] * 0.5])
            ps.append(pv / (np.linalg.norm(pv) + 1e-8))
            af.append([1.0, rms_max, rms_min, rms_w, cc, rms_w * max(cc, 0.0), svr])

        Xl_m, Yp_m, Yf_m, bd_m, ps_m, af_m = (
            np.vstack(Xl),
            np.vstack(Yp),
            np.vstack(Yf),
            np.vstack(bd),
            np.vstack(ps),
            np.vstack(af),
        )
        Yr_m = Yp_m - bd_m
        Zr_m = Yr_m @ vk.T

        oof_dr = np.zeros((n_a, 1))
        oof_ksim = np.zeros((n_a, 1))
        ab_s, ad_s = np.zeros(n_a), np.zeros(n_a)

        for il in range(n_a):
            kp = np.arange(n_a) != il
            sh_loo = [s for s in shared if s != tr_sms[il]]
            bgl = est_bg(raw_de, sh_loo)[tgt_ct] if len(sh_loo) >= 3 else bg_de[tgt_ct]
            rl = Ridge(alpha=70.0).fit(Xl_m[kp], Zr_m[kp])
            dzl = (rl.predict(Xl_m[il : il + 1])[0] * ww) @ vk
            sims = ps_m[kp] @ ps_m[il]
            oof_ksim[il, 0] = float(np.max(sims))
            kw = np.exp(kt * np.maximum(sims, 0.0)) - 1.0
            dyk = (kw / (np.sum(kw) + 4.5)) @ ((Yr_m[kp] @ vk.T) @ vk) if np.sum(kw) > 1e-8 else 0.0
            dv = bd_m[il] + 0.50 * dzl + 0.50 * dyk
            ub = bgl / (float(np.sqrt(np.mean(bgl ** 2))) + 1e-8)
            dr = float(np.sqrt(np.mean(dv ** 2)) + 1e-8)
            ud = dv / dr
            oof_dr[il, 0] = dr
            gm = np.array([[np.mean(ub * ub), np.mean(ub * ud)], [np.mean(ub * ud), np.mean(ud * ud)]]) + 1e-4 * np.eye(2)
            wo = np.linalg.solve(gm, np.array([np.mean(Yf_m[il] * ub), np.mean(Yf_m[il] * ud)]))
            ab_s[il] = np.clip(wo[0], 0.0, 1.5)
            ad_s[il] = np.clip(wo[1], 0.0, 3.8)

        ax_aug = np.hstack([af_m, oof_dr, oof_ksim])
        rab = Ridge(alpha=10.0).fit(ax_aug, ab_s)
        rad = Ridge(alpha=6.0).fit(ax_aug, ad_s)
        rfl = Ridge(alpha=70.0).fit(Xl_m, Zr_m)
        ub_f = bg_de[tgt_ct] / (float(np.sqrt(np.mean(bg_de[tgt_ct] ** 2))) + 1e-8)
        Yr_proj = (Yr_m @ vk.T) @ vk

        for rp in te_rows:
            sm = str(id_map.loc[rp, "sm_name"])
            zdet_w, zt_w, zlfc_w, zdiff, dp_w, rms_w, rms_max, rms_min, cc, svr = get_source_summary(sm, tgt_ct)
            zl = 0.55 * zdet_w + 0.45 * zt_w * 0.65
            d0 = (1.0 - db) * ((zl * ww) @ vk) + db * dp_w
            xq = np.concatenate(
                [zdet_w[:k_in], zdiff[:k_in], zt_w[:12], zlfc_w[:10], [rms_max, rms_min, cc, svr]]
            )[None, :]
            dzq = (rfl.predict(xq)[0] * ww) @ vk
            pv = np.concatenate([zdet_w[:k_p1], zt_w[:k_p2] * 0.5])
            pv /= np.linalg.norm(pv) + 1e-8
            sims = ps_m @ pv
            ksim = float(np.max(sims))
            kw = np.exp(kt * np.maximum(sims, 0.0)) - 1.0
            dyk = (kw / (np.sum(kw) + 4.5)) @ Yr_proj if np.sum(kw) > 1e-8 else 0.0
            dq = d0 + 0.50 * dzq + 0.50 * dyk
            dr = float(np.sqrt(np.mean(dq ** 2)) + 1e-8)
            ud = dq / dr
            aq = np.array([[1.0, rms_max, rms_min, rms_w, cc, rms_w * max(cc, 0.0), svr, dr, ksim]])
            abh = float(np.clip(rab.predict(aq)[0], 0.02, 1.2))
            adh = float(np.clip(rad.predict(aq)[0], 0.02, 3.5))
            row_pred = abh * ub_f + adh * ud
            if clip_val is not None:
                row_pred = np.clip(row_pred, -clip_val, clip_val)
            out_p[rp] = row_pred

    return out_p


# ==============================================================================
# Operator 2: Timaeus Gaussian-t Conditional Flow Model (Effective Rank-4 SVD Projection)
# ==============================================================================


class GeneProgramCodec(nn.Module):
    def __init__(self, v_init: np.ndarray, hidden_dim: int = 128) -> None:
        super().__init__()
        k_dim, g_dim = v_init.shape
        self.k_dim = k_dim
        self.g_dim = g_dim
        vt = torch.tensor(v_init, dtype=torch.float32)
        self.register_buffer("v_basis", vt)
        self.enc_linear = nn.Linear(g_dim, k_dim, bias=False)
        self.dec_linear = nn.Linear(k_dim, g_dim, bias=False)
        with torch.no_grad():
            self.enc_linear.weight.copy_(vt)
            self.dec_linear.weight.copy_(vt.T)
        self.enc_res1 = nn.Linear(k_dim, hidden_dim, bias=False)
        self.enc_res2 = nn.Linear(hidden_dim, k_dim, bias=False)
        self.dec_res1 = nn.Linear(k_dim, hidden_dim, bias=False)
        self.dec_res2 = nn.Linear(hidden_dim, k_dim, bias=False)
        with torch.no_grad():
            nn.init.orthogonal_(self.enc_res1.weight, gain=0.20)
            nn.init.zeros_(self.enc_res2.weight)
            nn.init.orthogonal_(self.dec_res1.weight, gain=0.20)
            nn.init.zeros_(self.dec_res2.weight)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc_linear(x) + self.enc_res2(torch.tanh(self.enc_res1(F.linear(x, self.v_basis))))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec_linear(z) + F.linear(self.dec_res2(torch.tanh(self.dec_res1(z))), self.v_basis.T)


class LoRALinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, rank: int = 16) -> None:
        super().__init__()
        self.rank = rank
        self.active_rank = rank
        self.base = nn.Linear(in_f, out_f, bias=True)
        self.lora_A = nn.Parameter(torch.zeros(rank, in_f, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, dtype=torch.float32))
        self.lora_enabled = False
        self.reset_lora()

    def reset_lora(self) -> None:
        self.active_rank = self.rank
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def delta_weight(self) -> torch.Tensor:
        k = self.active_rank
        return self.lora_B[:, :k] @ self.lora_A[:k, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.lora_enabled:
            k = self.active_rank
            out = out + F.linear(F.linear(x, self.lora_A[:k, :]), self.lora_B[:, :k])
        return out

    @torch.no_grad()
    def svd_truncate(self, target_rank: int) -> None:
        """Apply effective rank-k SVD adapter projection (zero-padded to rank-16, FP64 -> FP32)."""
        dw = self.delta_weight().detach().to(torch.float64)
        if float(torch.sum(dw * dw).item()) <= 1e-16:
            self.active_rank = min(target_rank, self.rank)
            return
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        k = min(target_rank, self.rank, len(s))
        sqrt_s = torch.sqrt(s[:k])
        b_new = torch.zeros_like(self.lora_B, dtype=torch.float64)
        a_new = torch.zeros_like(self.lora_A, dtype=torch.float64)
        b_new[:, :k] = u[:, :k] * sqrt_s.unsqueeze(0)
        a_new[:k, :] = sqrt_s.unsqueeze(1) * vh[:k, :]
        self.lora_B.copy_(b_new.to(torch.float32))
        self.lora_A.copy_(a_new.to(torch.float32))
        self.active_rank = int(k)


class FlowResBlock(nn.Module):
    def __init__(self, hidden_dim: int, cond_dim: int, rank: int = 16, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.cond_proj = LoRALinear(cond_dim, hidden_dim, rank=rank)
        self.fc1 = LoRALinear(hidden_dim, hidden_dim, rank=rank)
        self.fc2 = LoRALinear(hidden_dim, hidden_dim, rank=rank)
        self.drop = nn.Dropout(dropout)
        with torch.no_grad():
            self.fc2.base.weight.mul_(0.1)
            nn.init.zeros_(self.fc2.base.bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.norm(h) + self.cond_proj(cond)
        return h + self.fc2(self.drop(F.silu(self.fc1(x))))


class ConditionalFlowBackbone(nn.Module):
    def __init__(self, k_dim: int, cond_dim: int, n_ct: int, hidden_dim: int = 192, lora_rank: int = 16) -> None:
        super().__init__()
        self.k_dim = k_dim
        self.time_freqs = 8
        in_dim = k_dim + 2 * self.time_freqs + cond_dim
        self.in_proj = LoRALinear(in_dim, hidden_dim, rank=lora_rank)
        self.blocks = nn.ModuleList([FlowResBlock(hidden_dim, cond_dim, rank=lora_rank, dropout=0.20) for _ in range(3)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = LoRALinear(hidden_dim, k_dim, rank=lora_rank)
        with torch.no_grad():
            self.out_proj.base.weight.mul_(0.02)
            nn.init.zeros_(self.out_proj.base.bias)
            self.in_proj.base.weight[:, k_dim + 2 * self.time_freqs : k_dim + 2 * self.time_freqs + n_ct].zero_()
            for blk in self.blocks:
                blk.cond_proj.base.weight[:, :n_ct].zero_()

    def _time_emb(self, t: torch.Tensor) -> torch.Tensor:
        freqs = torch.arange(1, self.time_freqs + 1, device=t.device, dtype=t.dtype) * math.pi
        ang = t.unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(torch.cat([z_t, self._time_emb(t), cond], dim=-1)))
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_proj(self.out_norm(h))

    def lora_modules(self) -> list[LoRALinear]:
        return [m for m in self.modules() if isinstance(m, LoRALinear)]

    def set_lora_mode(self, enabled: bool, train_lora_only: bool) -> None:
        for p in self.parameters():
            p.requires_grad_(not train_lora_only)
        for m in self.lora_modules():
            m.lora_enabled = enabled
            m.lora_A.requires_grad_(enabled and train_lora_only)
            m.lora_B.requires_grad_(enabled and train_lora_only)

    def reset_all_lora(self) -> None:
        for m in self.lora_modules():
            m.reset_lora()

    def lora_l2_penalty(self) -> torch.Tensor:
        return sum((torch.sum(m.delta_weight() ** 2) for m in self.lora_modules()), torch.tensor(0.0))

    @torch.no_grad()
    def integrate_ode(self, z0: torch.Tensor, cond: torch.Tensor, n_steps: int = 8) -> torch.Tensor:
        self.eval()
        z = z0.clone()
        dt = 1.0 / float(n_steps)
        bsz = z.shape[0]
        for s in range(n_steps):
            t0 = torch.full((bsz,), s * dt, dtype=z.dtype)
            tm = torch.full((bsz,), (s + 0.5) * dt, dtype=z.dtype)
            v1 = self(z, t0, cond)
            v2 = self(z + 0.5 * dt * v1, tm, cond)
            z = z + dt * v2
        return z


class LineageSusceptibilityHead(nn.Module):
    def __init__(self, n_lineages: int, n_genes: int) -> None:
        super().__init__()
        self.vel_scale = nn.Parameter(torch.ones(n_lineages, 1, dtype=torch.float32))
        self.log_gain = nn.Parameter(torch.zeros(n_lineages, n_genes, dtype=torch.float32))
        self.offset = nn.Parameter(torch.zeros(n_lineages, n_genes, dtype=torch.float32))

    def forward(self, x_prior: torch.Tensor, dx: torch.Tensor, ct_idx: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x_t = x_prior + torch.clamp(self.vel_scale[ct_idx], 0.0, 2.0) * dx
        return x_t * torch.exp(torch.clamp(self.log_gain[ct_idx], -0.45, 0.45)) + self.offset[ct_idx] * gate.unsqueeze(-1)

    def reg_loss(self) -> torch.Tensor:
        return 0.2 * torch.mean((self.vel_scale - 1.0) ** 2) + torch.mean(self.log_gain ** 2) + 2.5 * torch.mean(self.offset ** 2)


def run_gaussian_t_flow_seed(
    obs: pd.DataFrame,
    y_train_de: np.ndarray,
    y_train_t: np.ndarray,
    y_train_lfc: np.ndarray,
    cell_log_counts: dict[str, float],
    id_map: pd.DataFrame,
    source_cts: list[str],
    target_cts: list[str],
    all_cts: list[str],
    clip_val: float | None,
    seed_idx: int,
    svd_rank: int | None = None,
) -> np.ndarray:
    s_codec = derive_seed(MASTER_SEED, "viash_timaeus", "codec", seed_idx)
    s_base = derive_seed(MASTER_SEED, "viash_timaeus", "base", seed_idx)
    s_d = derive_seed(MASTER_SEED, "viash_timaeus", "wm_d", seed_idx)
    s_snap = derive_seed(MASTER_SEED, "viash_timaeus", "snap", seed_idx)

    # Zero-pinned lineage-balanced frozen spectral chart (K=64)
    set_seed(s_codec)
    ct_counts = obs["cell_type"].value_counts().to_dict()
    rw = np.array([1.0 / math.sqrt(max(ct_counts[c], 1)) for c in obs["cell_type"]], dtype=np.float64)
    rw /= np.mean(rw)
    lfc_scale = float(np.std(y_train_t) / max(np.std(y_train_lfc), 1e-6)) * 0.35
    mv = np.vstack([y_train_t.astype(np.float64) * rw[:, None], (y_train_lfc.astype(np.float64) * lfc_scale) * rw[:, None]])
    _, _, vt = np.linalg.svd(mv, full_matrices=False)
    k_dim = min(64, vt.shape[0] - 1)
    codec = GeneProgramCodec(vt[:k_dim].astype(np.float32), hidden_dim=128)
    opt_c = torch.optim.AdamW(codec.parameters(), lr=1.5e-3, weight_decay=1e-3)
    x_tr_t = torch.tensor(y_train_t, dtype=torch.float32)
    w_tr = torch.tensor([1.0 / max(ct_counts[c], 1) for c in obs["cell_type"]], dtype=torch.float32)
    w_tr /= w_tr.sum()
    codec.train()
    for _ in range(180):
        opt_c.zero_grad()
        x_hat = codec.decode(codec.encode(x_tr_t))
        loss = torch.sum(w_tr * torch.sqrt(torch.mean((x_tr_t - x_hat) ** 2, dim=1) + 1e-6))
        loss.backward()
        opt_c.step()
    codec.eval()
    for p in codec.parameters():
        p.requires_grad_(False)

    ct_to_idx = {c: i for i, c in enumerate(all_cts)}
    n_ct = len(all_cts)
    with torch.no_grad():
        z_all = codec.encode(x_tr_t).cpu().numpy()
        z_lfc_all = F.linear(torch.tensor(y_train_lfc, dtype=torch.float32), codec.v_basis).cpu().numpy()

    pair = {(str(r["cell_type"]), str(r["sm_name"])): int(i) for i, r in obs.iterrows()}
    shared = sorted(set.intersection(*[set(obs.loc[obs["cell_type"] == c, "sm_name"]) for c in all_cts]))
    if len(shared) < 2:
        shared = sorted(obs["sm_name"].unique().tolist())

    # LOO-calibrated (a_prior, b_prior) on shared anchors
    best_a, best_b, best_err = 0.40, 0.50, 1e9
    if len(shared) >= 4:
        for ac in [0.25, 0.40, 0.55]:
            for bc in [0.35, 0.50, 0.65]:
                errs = []
                for h_sm in shared:
                    rem = [s for s in shared if s != h_sm]
                    ct_anc = {
                        c: np.mean([z_all[pair[(c, s)]] for s in rem if (c, s) in pair], axis=0) for c in all_cts
                    }
                    src_anc = np.mean([ct_anc[sc] for sc in source_cts], axis=0)
                    src_h = np.mean([z_all[pair[(sc, h_sm)]] for sc in source_cts if (sc, h_sm) in pair], axis=0)
                    for tc in target_cts:
                        if (tc, h_sm) not in pair:
                            continue
                        z0_c = ac * ct_anc[tc] + bc * (src_h - src_anc)
                        xc = codec.decode(torch.tensor(z0_c[None, :], dtype=torch.float32)).detach().cpu().numpy()[0]
                        errs.append(float(np.sqrt(np.mean((t_score_to_de(xc, clip_val) - y_train_de[pair[(tc, h_sm)]]) ** 2))))
                if errs and float(np.mean(errs)) < best_err:
                    best_err = float(np.mean(errs))
                    best_a, best_b = ac, bc

    anc_lat = {
        c: np.mean([z_all[pair[(c, s)]] for s in shared if (c, s) in pair], axis=0).astype(np.float32) for c in all_cts
    }
    src_anc_lat = np.mean([anc_lat[sc] for sc in source_cts], axis=0).astype(np.float32)
    n_tgt_anc = min(sum(1 for c in obs["cell_type"] if c == tc) for tc in target_cts)
    bayes_shrink = float(n_tgt_anc) / float(n_tgt_anc + 22.0)

    lc_vals = np.array([cell_log_counts.get(c, 5.0) for c in all_cts], dtype=np.float32)
    lc_m, lc_s = float(lc_vals.mean()), float(lc_vals.std() + 1e-6)

    def make_prior_and_cond(sm: str, tgt_ct: str, excl_self: bool):
        excl = tgt_ct if excl_self else None
        s_cts = [c for c in source_cts if c != excl and (c, sm) in pair]
        if not s_cts:
            s_cts = [c for c in all_cts if c != excl and (c, sm) in pair]
        if not s_cts:
            s_cts = [c for c in all_cts if (c, sm) in pair]
        z_src = np.mean([z_all[pair[(c, sm)]] for c in s_cts], axis=0).astype(np.float32)
        zl_src = np.mean([z_lfc_all[pair[(c, sm)]] for c in s_cts], axis=0).astype(np.float32)
        raw_m = np.mean([y_train_de[pair[(c, sm)]] for c in s_cts], axis=0)
        z_diff = (
            (z_all[pair[(s_cts[0], sm)]] - z_all[pair[(s_cts[-1], sm)]]).astype(np.float32)
            if (len(s_cts) >= 2 and excl not in source_cts)
            else np.zeros(k_dim, dtype=np.float32)
        )
        rms = float(np.sqrt(np.mean(raw_m ** 2)))
        stats = np.array([math.log1p(rms), float(np.mean(np.abs(raw_m) > 1.301)), float(np.max(np.abs(raw_m)) / 4.0)], dtype=np.float32)
        gate = float(np.tanh(rms / 0.8))
        z0 = (best_a * gate * anc_lat[tgt_ct] + best_b * (z_src - gate * src_anc_lat)).astype(np.float32)
        onehot = np.zeros(n_ct, dtype=np.float32)
        onehot[ct_to_idx[tgt_ct]] = 0.35
        lc_n = np.array([(cell_log_counts.get(tgt_ct, 5.0) - lc_m) / lc_s], dtype=np.float32)
        cond = np.concatenate([onehot, lc_n, anc_lat[tgt_ct] - src_anc_lat, z_src, 0.25 * zl_src, 0.5 * z_diff, stats]).astype(np.float32)
        return z0, cond, gate

    tr_rows = []
    for i, r in obs.iterrows():
        ct, sm = str(r["cell_type"]), str(r["sm_name"])
        z0, cond, gate = make_prior_and_cond(sm, ct, excl_self=True)
        ze = z_all[int(i)].astype(np.float32)
        sh = 0.65 if ct in source_cts else bayes_shrink
        tr_rows.append(
            {
                "cell_type": ct,
                "ct_idx": ct_to_idx[ct],
                "z0": z0,
                "z1_bayes": (z0 + sh * (ze - z0)).astype(np.float32),
                "y_de": y_train_de[int(i)].astype(np.float32),
                "cond": cond,
                "rms_mag": float(np.sqrt(np.mean(y_train_de[int(i)] ** 2))),
                "gate": gate,
            }
        )

    for c in all_cts:
        sub = [r for r in tr_rows if r["cell_type"] == c]
        mags = np.array([r["rms_mag"] for r in sub])
        qs = np.quantile(mags, [0.25, 0.5, 0.75]) if len(mags) >= 4 else np.array([0.5, 1.0, 1.5])
        for r in sub:
            r["mag_bin"] = int(np.searchsorted(qs, r["rms_mag"]))

    cond_dim = len(tr_rows[0]["cond"])
    zero_conds = []
    for ci in range(n_ct):
        zc = np.zeros(cond_dim, dtype=np.float32)
        zc[ci] = 0.35
        zero_conds.append(zc)

    # Train Base Flow strictly on source_cts
    set_seed(s_base)
    rng_b = np.random.default_rng(s_base)
    src_rows = [r for r in tr_rows if r["cell_type"] in source_cts]
    base_model = ConditionalFlowBackbone(k_dim=k_dim, cond_dim=cond_dim, n_ct=n_ct, hidden_dim=192, lora_rank=16)
    base_model.set_lora_mode(enabled=False, train_lora_only=False)
    opt_b = torch.optim.AdamW([p for p in base_model.parameters() if p.requires_grad], lr=1.0e-3, weight_decay=2e-3)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=700, eta_min=1e-4)
    base_model.train()
    for _ in range(700):
        idx = rng_b.integers(0, len(src_rows), size=64)
        z0_l, z1_l, c_l = [], [], []
        for j in idx:
            if rng_b.random() < 0.15:
                z0_l.append(np.zeros(k_dim, dtype=np.float32))
                z1_l.append(np.zeros(k_dim, dtype=np.float32))
                c_l.append(zero_conds[int(rng_b.integers(0, n_ct))])
            else:
                rr = src_rows[int(j)]
                z0_l.append(rr["z0"])
                z1_l.append(rr["z1_bayes"])
                c_l.append(rr["cond"])
        z0 = torch.tensor(np.stack(z0_l), dtype=torch.float32)
        z1 = torch.tensor(np.stack(z1_l), dtype=torch.float32)
        cond = torch.tensor(np.stack(c_l), dtype=torch.float32)
        t = torch.rand(64, dtype=torch.float32)
        zt = (1.0 - t.unsqueeze(-1)) * z0 + t.unsqueeze(-1) * z1
        loss = torch.mean(torch.sqrt(torch.mean((base_model(zt, t, cond) - (z1 - z0)) ** 2, dim=-1) + 1e-6))
        opt_b.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.5)
        opt_b.step()
        sched_b.step()
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    # Eval-Mode Velocity Anchor + Two-Level Domain-Balanced Batching + 15% Identity (r=16)
    tgt_rows_tr = [r for r in tr_rows if r["cell_type"] in target_cts]
    buckets: dict[tuple[str, int], list[int]] = {}
    for pos, r in enumerate(tgt_rows_tr):
        buckets.setdefault((r["cell_type"], int(r["mag_bin"])), []).append(pos)
    bkeys = list(buckets.keys())

    unlab_z0_l, unlab_c_l = [], []
    for sm in sorted(obs["sm_name"].unique().tolist()):
        for tc in target_cts:
            zu, cu, _ = make_prior_and_cond(sm, tc, excl_self=False)
            unlab_z0_l.append(zu)
            unlab_c_l.append(cu)
    unlab_z0 = torch.tensor(np.stack(unlab_z0_l), dtype=torch.float32)
    unlab_c = torch.tensor(np.stack(unlab_c_l), dtype=torch.float32)

    def sample_batch(rng: np.random.Generator, bsz: int, id_frac: float):
        z0_l, z1_l, c_l, t_pos = [], [], [], []
        tgt_ct_idxs = [ct_to_idx[tc] for tc in target_cts]
        for _ in range(bsz):
            if rng.random() < id_frac:
                if rng.random() < 0.65:
                    ci = int(rng.choice(tgt_ct_idxs))
                    z0_l.append(np.zeros(k_dim, dtype=np.float32))
                    z1_l.append(np.zeros(k_dim, dtype=np.float32))
                    c_l.append(zero_conds[ci])
                    t_pos.append(-1)
                else:
                    sr = src_rows[int(rng.integers(0, len(src_rows)))]
                    z0_l.append(sr["z0"])
                    z1_l.append(sr["z1_bayes"])
                    c_l.append(sr["cond"])
                    t_pos.append(-2)
            else:
                bk = bkeys[int(rng.integers(0, len(bkeys)))]
                p = buckets[bk][int(rng.integers(0, len(buckets[bk])))]
                rr = tgt_rows_tr[p]
                z0_l.append(rr["z0"])
                z1_l.append(rr["z1_bayes"])
                c_l.append(rr["cond"])
                t_pos.append(p)
        return np.stack(z0_l), np.stack(z1_l), np.stack(c_l), t_pos

    set_seed(s_d)
    rng_d = np.random.default_rng(s_d)
    model_d = copy.deepcopy(base_model)
    model_d.reset_all_lora()
    model_d.set_lora_mode(enabled=True, train_lora_only=True)
    opt_d = torch.optim.AdamW([p for p in model_d.parameters() if p.requires_grad], lr=8e-4, weight_decay=2e-3)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=600, eta_min=8e-5)

    for _ in range(600):
        z0_np, z1_np, c_np, _ = sample_batch(rng_d, 32, 0.15)
        z0 = torch.tensor(z0_np, dtype=torch.float32)
        z1 = torch.tensor(z1_np, dtype=torch.float32)
        cond = torch.tensor(c_np, dtype=torch.float32)
        t = torch.rand(32, dtype=torch.float32)
        zt = (1.0 - t.unsqueeze(-1)) * z0 + t.unsqueeze(-1) * z1
        model_d.train()
        loss_flow = torch.mean(torch.sqrt(torch.mean((model_d(zt, t, cond) - (z1 - z0)) ** 2, dim=-1) + 1e-6))

        a_idx = rng_d.integers(0, len(unlab_z0), size=32)
        za, ca, ta = unlab_z0[a_idx], unlab_c[a_idx], torch.rand(32, dtype=torch.float32)
        with torch.no_grad():
            vb0 = base_model(za, torch.zeros_like(ta), ca)
            zta = za + ta.unsqueeze(-1) * vb0
            v_ref = base_model(zta, ta, ca)
        model_d.eval()
        loss_anc = torch.mean(torch.sqrt(torch.mean((model_d(zta, ta, ca) - v_ref) ** 2, dim=-1) + 1e-8))
        loss = loss_flow + 0.35 * loss_anc + 1.5e-3 * model_d.lora_l2_penalty()
        opt_d.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model_d.parameters() if p.requires_grad], 1.5)
        opt_d.step()
        sched_d.step()

    # Optional low-rank SVD adapter projection (disabled by default: full rank-16 selected by 5-fold CV)
    if svd_rank is not None:
        for m in model_d.lora_modules():
            if svd_rank < m.rank:
                m.svd_truncate(target_rank=svd_rank)

    # 10% step-budget (60 steps) interface calibration
    set_seed(s_snap)
    rng_s = np.random.default_rng(s_snap)
    head = LineageSusceptibilityHead(n_lineages=n_ct, n_genes=codec.g_dim)
    y_de_tgt = torch.tensor(np.stack([r["y_de"] for r in tgt_rows_tr]), dtype=torch.float32)
    params = [p for p in model_d.parameters() if p.requires_grad] + list(head.parameters())
    opt_s = torch.optim.AdamW(params, lr=6e-4, weight_decay=5e-4)

    for _ in range(60):
        z0_np, _, c_np, t_pos = sample_batch(rng_s, 28, 0.10)
        valid = [pos for pos, bi in enumerate(t_pos) if bi >= 0]
        if not valid:
            continue
        b_idx = [t_pos[pos] for pos in valid]
        z0 = torch.tensor(z0_np[valid], dtype=torch.float32)
        cond = torch.tensor(c_np[valid], dtype=torch.float32)
        yt = y_de_tgt[b_idx]
        cti = torch.tensor([tgt_rows_tr[i]["ct_idx"] for i in b_idx], dtype=torch.long)
        gates = torch.tensor([tgt_rows_tr[i]["gate"] for i in b_idx], dtype=torch.float32)

        model_d.eval()
        z = z0
        for st_i in range(4):
            t0 = torch.full((len(z),), st_i * 0.25, dtype=torch.float32)
            tm = torch.full((len(z),), (st_i + 0.5) * 0.25, dtype=torch.float32)
            v1 = model_d(z, t0, cond)
            z = z + 0.25 * model_d(z + 0.125 * v1, tm, cond)

        xp = codec.decode(z0)
        xf = codec.decode(z)
        head.train()
        xt_p = head(xp, xf - xp, cti, gates)
        p_two = torch.clamp(2.0 * torch.special.ndtr(-torch.abs(xt_p)), min=1e-12, max=1.0)
        de_p = -torch.log10(p_two) * torch.sign(xt_p)
        if clip_val is not None:
            de_p = torch.clamp(de_p, -clip_val, clip_val)
        loss = torch.mean(torch.sqrt(torch.mean((de_p - yt) ** 2, dim=-1) + 1e-6)) + 1e-3 * model_d.lora_l2_penalty() + 0.08 * head.reg_loss()
        opt_s.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt_s.step()

    # Predict target id_map
    model_d.eval()
    head.eval()
    q_z0, q_c, q_ct, q_g = [], [], [], []
    for _, row in id_map.iterrows():
        tc, sm = str(row["cell_type"]), str(row["sm_name"])
        z0_q, c_q, g_q = make_prior_and_cond(sm, tc, excl_self=True)
        q_z0.append(z0_q)
        q_c.append(c_q)
        q_ct.append(ct_to_idx[tc])
        q_g.append(g_q)

    with torch.no_grad():
        z0_t = torch.tensor(np.stack(q_z0), dtype=torch.float32)
        c_t = torch.tensor(np.stack(q_c), dtype=torch.float32)
        z1_h = model_d.integrate_ode(z0_t, c_t, n_steps=8)
        xp = codec.decode(z0_t)
        xf = codec.decode(z1_h)
        x_out = head(xp, xf - xp, torch.tensor(q_ct, dtype=torch.long), torch.tensor(q_g, dtype=torch.float32))
    return t_score_to_de(x_out.cpu().numpy(), clip_val=clip_val)


def _resolve_optional_par(par_dict: dict[str, Any], meta_dict: dict[str, Any]) -> tuple[str, int, float, str]:
    layer_raw = par_dict.get("layer")
    layer_name = "clipped_sign_log10_pval" if layer_raw is None or str(layer_raw) == "" else str(layer_raw)
    n_seeds_raw = par_dict.get("n_seeds")
    n_seeds = 5 if n_seeds_raw is None else int(n_seeds_raw)
    flow_w_raw = par_dict.get("flow_weight")
    flow_w = 0.45 if flow_w_raw is None else float(flow_w_raw)
    method_raw = meta_dict.get("name")
    method_id = "timaeus_pp" if method_raw is None or str(method_raw) == "" else str(method_raw)
    return layer_name, n_seeds, flow_w, method_id


def run_method(par_dict: dict[str, Any], meta_dict: dict[str, Any]) -> None:
    t0 = time.time()
    env_threads = os.environ.get("OMP_NUM_THREADS")
    n_threads = max(1, int(env_threads)) if env_threads and env_threads.isdigit() else min(4, os.cpu_count() or 2)
    torch.set_num_threads(n_threads)

    layer_name, n_seeds, flow_w, method_id = _resolve_optional_par(par_dict, meta_dict)
    print(f"[timaeus_pp] Reading {par_dict['de_train']} and {par_dict['id_map']} ...", flush=True)
    de_train = ad.read_h5ad(par_dict["de_train"])
    id_map = pd.read_csv(par_dict["id_map"])
    gene_names = [str(g) for g in de_train.var_names]

    raw_target = np.asarray(de_train.layers[layer_name], dtype=np.float64)
    is_clipped = ("clipped" in layer_name) or (float(np.max(np.abs(raw_target))) <= 4.0001)
    clip_val = 4.0 if is_clipped else None

    raw_t = np.asarray(de_train.layers["t"], dtype=np.float64) if "t" in de_train.layers else de_to_t_score(np.clip(raw_target, -12.0, 12.0)).astype(np.float64)
    raw_lfc = np.asarray(de_train.layers["logFC"], dtype=np.float64) if "logFC" in de_train.layers else raw_target * 0.35
    sc_obs = de_train.uns.get("single_cell_obs")

    obs = de_train.obs.reset_index(drop=True).copy()
    obs["cell_type"] = obs["cell_type"].astype(str)
    obs["sm_name"] = obs["sm_name"].astype(str)

    all_cts = sorted(obs["cell_type"].unique().tolist())
    target_cts = sorted(id_map["cell_type"].astype(str).unique().tolist())
    source_cts = [c for c in all_cts if c not in target_cts]
    if not source_cts:
        source_cts = list(all_cts)

    # Extract cell log counts strictly from non-control cells in single_cell_obs
    cell_log_counts: dict[str, float] = {c: 5.0 for c in all_cts}
    if sc_obs is not None and "cell_type" in sc_obs.columns and "sm_name" in sc_obs.columns:
        controls3 = {"Dabrafenib", "Belinostat", "Dimethyl Sulfoxide"}
        sub = sc_obs[~sc_obs["sm_name"].astype(str).isin(controls3)]
        if len(sub) == 0:
            sub = sc_obs
        means = sub.groupby(["cell_type", "sm_name"], observed=True).size().groupby("cell_type", observed=True).mean()
        t_sub_vals = [float(v) for k, v in means.items() if str(k).startswith("T ")]
        for c in all_cts:
            if c in means.index:
                cell_log_counts[c] = float(np.log1p(means.loc[c]))
            elif c == "T cells" and t_sub_vals:
                cell_log_counts[c] = float(np.log1p(np.sum(t_sub_vals)))

    print("[timaeus_pp] Computing Wiener-filtered dual biophysical operator ...", flush=True)
    pred_dual = run_wiener_dual_operator(
        obs=obs,
        raw_target_layer=raw_target,
        raw_t_layer=raw_t,
        raw_lfc_layer=raw_lfc,
        sc_obs=sc_obs,
        id_map=id_map,
        source_cts=source_cts,
        target_cts=target_cts,
        all_cts=all_cts,
        clip_val=clip_val,
    )

    if flow_w > 0.0 and n_seeds > 0:
        y_tr_t = de_to_t_score(np.clip(raw_target, -4.0, 4.0) if is_clipped else np.clip(raw_target, -12.0, 12.0))
        flow_preds = []
        for s_i in range(n_seeds):
            print(f"[timaeus_pp] Running Timaeus Gaussian-t Flow seed {s_i+1}/{n_seeds} ...", flush=True)
            fp = run_gaussian_t_flow_seed(
                obs=obs,
                y_train_de=raw_target,
                y_train_t=y_tr_t,
                y_train_lfc=raw_lfc.astype(np.float32),
                cell_log_counts=cell_log_counts,
                id_map=id_map,
                source_cts=source_cts,
                target_cts=target_cts,
                all_cts=all_cts,
                clip_val=clip_val,
                seed_idx=s_i,
            )
            flow_preds.append(fp)
        pred_flow = np.mean(flow_preds, axis=0)
        final_pred = (1.0 - flow_w) * pred_dual + flow_w * pred_flow
    else:
        final_pred = pred_dual

    if clip_val is not None:
        final_pred = np.clip(final_pred, -clip_val, clip_val)
    final_pred = np.nan_to_num(final_pred, nan=0.0, posinf=4.0, neginf=-4.0)

    obs_index = pd.Index(id_map["id"] if "id" in id_map.columns else id_map.index).astype(str)
    output = ad.AnnData(
        layers={"prediction": final_pred.astype(np.float64)},
        obs=pd.DataFrame(index=obs_index),
        var=pd.DataFrame(index=gene_names),
        uns={
            "dataset_id": de_train.uns.get("dataset_id", "unknown_dataset"),
            "method_id": method_id,
        },
    )
    output.write_h5ad(par_dict["output"], compression="gzip")
    print(f"[timaeus_pp] Wrote {par_dict['output']} {final_pred.shape} in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    # Support both Viash injected `par` execution and direct CLI testing
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--de_train", default=None)
    parser.add_argument("--id_map", default=None)
    parser.add_argument("--layer", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--n_seeds", type=int, default=None)
    parser.add_argument("--flow_weight", type=float, default=None)
    args, _ = parser.parse_known_args()
    for k_arg in ["de_train", "id_map", "layer", "output", "n_seeds", "flow_weight"]:
        val = getattr(args, k_arg)
        if val is not None:
            par[k_arg] = val
    run_method(par, meta)
