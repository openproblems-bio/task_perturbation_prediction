"""PowerTensorChem-PP (`power_tensor_chem`) Viash component for `task_perturbation_prediction`."""
from __future__ import annotations

from itertools import combinations
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.stats import norm, rankdata
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, normalize
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

## VIASH START
par = {
    "de_train": "resources/datasets/neurips-2023-data/de_train.h5ad",
    "id_map": "resources/datasets/neurips-2023-data/id_map.csv",
    "layer": "clipped_sign_log10_pval",
    "output": "output.h5ad",
    "output_model": None,
    "n_pca": 72,
    "n_mlp_seeds": 4,
    "mlp_epochs": 140,
    "n_trees": 600,
    "use_pseudolabel": True,
    "skip_internal_cv": False,
    "seed": 0,
}
meta = {
    "name": "power_tensor_chem",
}
## VIASH END


# ---------------- Probit Link & Composite Objective ----------------

def de_to_t_score(de: np.ndarray, clip_t: float = 6.5) -> np.ndarray:
    arr = np.asarray(de, dtype=np.float64)
    p_val = np.clip(10.0 ** (-np.abs(arr)), 1e-180, 1.0)
    t = -norm.ppf(p_val / 2.0) * np.sign(arr)
    return np.clip(np.nan_to_num(t, nan=0.0, posinf=clip_t, neginf=-clip_t), -clip_t, clip_t)


def t_score_to_de(t_score: np.ndarray, clip_de: float | None = 4.0) -> np.ndarray:
    arr = np.asarray(t_score, dtype=np.float64)
    p_val = np.clip(norm.cdf(-np.abs(arr)) * 2.0, 1e-180, 1.0)
    de = -np.log10(p_val) * np.sign(arr)
    if clip_de is not None:
        de = np.clip(de, -clip_de, clip_de)
    return np.nan_to_num(de, nan=0.0)


def _rowwise_mrrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(diff * diff, axis=1)).mean())


def _composite_objective(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    diff = yt - yp
    mrrmse = float(np.sqrt(np.mean(diff * diff, axis=1)).mean())
    mmae = float(np.mean(np.abs(diff), axis=1).mean())
    den = np.sqrt(np.sum(yt * yt, axis=1) * np.sum(yp * yp, axis=1))
    cos = float(np.mean(np.where(den > 1e-12, np.sum(yt * yp, axis=1) / np.maximum(den, 1e-12), 0.0)))
    return 0.65 * mrrmse + 0.25 * mmae + 0.10 * (1.0 - cos)


# ---------------- Offline Multi-Scale SMILES Chemical Features ----------------

def _build_smiles_features(
    sm_names: list[str], sm_to_smiles: dict[str, str], n_svd: int = 24, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    D = len(sm_names)
    smiles_list = [str(sm_to_smiles.get(s, "")) for s in sm_names]
    if D <= 1 or all(len(x) < 2 for x in smiles_list):
        return np.eye(D, dtype=np.float64), np.zeros((D, 4), dtype=np.float32)

    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1, sublinear_tf=True)
    X_ng = vec.fit_transform(smiles_list)

    tokens = [
        "C", "c", "N", "n", "O", "o", "S", "s", "F", "Cl", "Br", "P",
        "=", "#", "(", ")", "[", "]", "@", "+", "-", "1", "2", "3", "4",
    ]
    desc = np.zeros((D, len(tokens) + 3), dtype=np.float64)
    for i, sm in enumerate(smiles_list):
        L = max(len(sm), 1)
        desc[i, 0] = np.log1p(L)
        desc[i, 1] = sum(1 for ch in sm if ch.islower()) / L
        desc[i, 2] = (sm.count("N") + sm.count("n") + sm.count("O") + sm.count("o")) / L
        for j, tk in enumerate(tokens):
            desc[i, 3 + j] = sm.count(tk) / np.sqrt(L)
    desc_std = StandardScaler().fit_transform(desc)
    desc_n = normalize(desc_std, norm="l2", axis=1)

    ng_n = normalize(X_ng, norm="l2", axis=1)
    K_ng = (ng_n @ ng_n.T).toarray().astype(np.float64)
    K_ds = (desc_n @ desc_n.T).astype(np.float64)
    K_chem = np.clip(0.70 * K_ng + 0.30 * K_ds, 0.0, 1.0)

    X_comb = sp.hstack([ng_n * np.sqrt(0.70), sp.csr_matrix(desc_n * np.sqrt(0.30))], format="csr")
    k_eff = min(n_svd, X_comb.shape[0] - 1, X_comb.shape[1] - 1)
    if k_eff >= 2:
        Z_chem = TruncatedSVD(n_components=k_eff, random_state=seed).fit_transform(X_comb).astype(np.float32)
        Z_chem = normalize(Z_chem, norm="l2", axis=1)
    else:
        Z_chem = desc_n.astype(np.float32)
    return K_chem, Z_chem


# ---------------- Dataset-Agnostic Anchor & Power Context ----------------

def _extract_context(
    Y_df: pd.DataFrame,
    id_map: pd.DataFrame,
    logfc_df: pd.DataFrame | None = None,
    sc_obs: pd.DataFrame | None = None,
    sm_to_smiles: dict[str, str] | None = None,
    use_probit: bool = True,
    seed: int = 0,
) -> dict:
    idx_frame = Y_df.index.to_frame(index=False)
    all_cts = sorted(set(idx_frame["cell_type"].unique()) | set(id_map["cell_type"].unique()))
    test_cts = sorted(id_map["cell_type"].unique())
    train_cts = sorted([c for c in all_cts if c not in test_cts])
    if not train_cts:
        train_cts = all_cts

    ct_by_sm = idx_frame.groupby("sm_name")["cell_type"].apply(set).to_dict()
    anchor_drugs = sorted([
        sm for sm, cts in ct_by_sm.items()
        if any(c in cts for c in test_cts) and any(c in cts for c in train_cts)
    ])
    if len(anchor_drugs) < 3:
        counts_sm = idx_frame["sm_name"].value_counts()
        anchor_drugs = sorted(counts_sm.head(min(17, len(counts_sm))).index.tolist())

    all_drugs = sorted(set(idx_frame["sm_name"].unique()) | set(id_map["sm_name"].unique()))

    ct_power = {c: 1.0 for c in all_cts}
    if sc_obs is not None and isinstance(sc_obs, pd.DataFrame) and "cell_type" in sc_obs.columns and "sm_name" in sc_obs.columns:
        cnt = sc_obs.groupby(["cell_type", "sm_name"], observed=True).size().unstack(fill_value=0)
        shared = [d for d in anchor_drugs if d in cnt.columns]
        med_c = cnt[shared].median(axis=1) if shared else cnt.median(axis=1)
        med_all = max(float(med_c.median()), 1.0)
        for c in all_cts:
            if c in med_c.index and float(med_c.loc[c]) > 0:
                ct_power[c] = float(np.sqrt(float(med_c.loc[c]) / med_all))

    Y_raw = Y_df.values.astype(np.float64)
    Yt = de_to_t_score(Y_raw) if use_probit else Y_raw.copy()
    L_aligned = logfc_df.reindex(Y_df.index).fillna(0.0).values.astype(np.float64) if logfc_df is not None else None
    K_chem, Z_chem = _build_smiles_features(all_drugs, sm_to_smiles or {}, n_svd=24, seed=seed)

    return {
        "all_cts": all_cts,
        "train_cts": train_cts,
        "test_cts": test_cts,
        "anchor_drugs": anchor_drugs,
        "all_drugs": all_drugs,
        "ct2i": {c: i for i, c in enumerate(all_cts)},
        "sm2i": {d: i for i, d in enumerate(all_drugs)},
        "ct_power": ct_power,
        "Y_raw": Y_raw,
        "Yt": Yt,
        "L_aligned": L_aligned,
        "K_chem": K_chem,
        "Z_chem": Z_chem,
        "obs_cts": idx_frame["cell_type"].values,
        "obs_sms": idx_frame["sm_name"].values,
    }


def _fit_probit_pca(Yt: np.ndarray, n_comp: int, seed: int = 0) -> tuple[StandardScaler, PCA, np.ndarray]:
    k = max(1, min(n_comp, Yt.shape[0] - 1, Yt.shape[1] - 1))
    scaler = StandardScaler()
    Ys = scaler.fit_transform(Yt)
    pca = PCA(n_components=k, svd_solver="full", random_state=seed)
    Z = pca.fit_transform(Ys)
    return scaler, pca, Z


def _inv_probit_pca(Z_pred: np.ndarray, scaler: StandardScaler, pca: PCA, use_probit: bool, clip_de: float | None) -> np.ndarray:
    Yt_hat = scaler.inverse_transform(pca.inverse_transform(Z_pred))
    return t_score_to_de(Yt_hat, clip_de=clip_de) if use_probit else Yt_hat


# ---------------- Expert 1: AnchorBilinear-Ridge + Expr/logFC/SMILES Kernel Ridge ----------------

def _expert_anchor_bilinear_ridge(
    ctx: dict, id_map: pd.DataFrame, scaler: StandardScaler, pca: PCA, Z_obs: np.ndarray,
    use_probit: bool, clip_de: float | None,
) -> np.ndarray:
    K_out = Z_obs.shape[1]
    k_in = min(10, K_out)
    obs_cts, obs_sms = ctx["obs_cts"], ctx["obs_sms"]
    train_cts, anchor_drugs = ctx["train_cts"], ctx["anchor_drugs"]
    all_cts, all_drugs = ctx["all_cts"], ctx["all_drugs"]
    sm2i, K_chem = ctx["sm2i"], ctx["K_chem"]

    Z_df = pd.DataFrame(Z_obs, index=pd.MultiIndex.from_arrays([obs_cts, obs_sms], names=["cell_type", "sm_name"]))
    Zin_df = Z_df.iloc[:, :k_in]

    L_sm_feat = None
    if ctx["L_aligned"] is not None and ctx["L_aligned"].shape[0] >= 4:
        k_l = max(1, min(16, ctx["L_aligned"].shape[0] - 1, ctx["L_aligned"].shape[1] - 1))
        Zl = PCA(n_components=k_l, svd_solver="full", random_state=0).fit_transform(
            StandardScaler().fit_transform(ctx["L_aligned"])
        )
        Zl_df = pd.DataFrame(Zl, index=Z_df.index)
        L_sub = Zl_df[np.isin(obs_cts, train_cts)].unstack("cell_type")
        L_sub = L_sub.reindex(all_drugs).fillna(L_sub.mean())
        L_sm_feat = normalize(StandardScaler().fit_transform(L_sub.fillna(0.0).values), norm="l2", axis=1)

    X_ct_raw = Zin_df[np.isin(obs_sms, anchor_drugs)].unstack("sm_name").reindex(all_cts)
    X_ct_raw = X_ct_raw.fillna(X_ct_raw.mean()).fillna(0.0)
    p_vec = np.array([ctx["ct_power"][c] for c in all_cts], dtype=np.float64)[:, None]
    X_ct_mat = StandardScaler().fit_transform(np.hstack([X_ct_raw.values, p_vec]))
    ct2row = {c: i for i, c in enumerate(all_cts)}

    pred_ct = np.zeros((len(id_map), K_out), dtype=np.float64)
    sm_groups: dict[str, list[tuple[str, int]]] = {}
    for idx_i, (c, d) in enumerate(zip(obs_cts, obs_sms)):
        sm_groups.setdefault(d, []).append((c, idx_i))
    global_mean_z = Z_obs.mean(axis=0)

    for i, (tc, td) in enumerate(zip(id_map["cell_type"].values, id_map["sm_name"].values)):
        rows = sm_groups.get(td, [])
        if len(rows) >= 2:
            r_cts = [ct2row[c] for c, _ in rows]
            r_idx = [ii for _, ii in rows]
            X_tr_a = X_ct_mat[r_cts]
            Y_tr_a = Z_obs[r_idx]
            lam = 1500.0
            mu_y = Y_tr_a.mean(axis=0)
            mu_x = X_tr_a.mean(axis=0)
            Xc = X_tr_a - mu_x
            xt = X_ct_mat[ct2row[tc]] - mu_x
            alpha = np.linalg.solve(Xc @ Xc.T + lam * np.eye(len(rows)), Y_tr_a - mu_y)
            pred_ct[i] = mu_y + (xt @ Xc.T) @ alpha
        elif len(rows) == 1:
            pred_ct[i] = Z_obs[rows[0][1]]
        else:
            pred_ct[i] = global_mean_z

    X_sm_raw = Zin_df[np.isin(obs_cts, train_cts)].unstack("cell_type").reindex(all_drugs)
    X_sm_raw = X_sm_raw.fillna(X_sm_raw.mean()).fillna(0.0)
    X_sm_expr = normalize(StandardScaler().fit_transform(X_sm_raw.values), norm="l2", axis=1)

    sq_e = np.clip(2.0 - 2.0 * (X_sm_expr @ X_sm_expr.T), 0.0, 4.0)
    K_expr = 0.55 * np.exp(-sq_e / max(float(np.median(sq_e)), 0.25)) + 0.45 * (X_sm_expr @ X_sm_expr.T)
    if L_sm_feat is not None:
        sq_l = np.clip(2.0 - 2.0 * (L_sm_feat @ L_sm_feat.T), 0.0, 4.0)
        K_lfc = 0.55 * np.exp(-sq_l / max(float(np.median(sq_l)), 0.25)) + 0.45 * (L_sm_feat @ L_sm_feat.T)
        K_drug = 0.62 * K_expr + 0.23 * K_lfc + 0.15 * K_chem
    else:
        K_drug = 0.85 * K_expr + 0.15 * K_chem

    ct_groups: dict[str, list[tuple[str, int]]] = {}
    for idx_i, (c, d) in enumerate(zip(obs_cts, obs_sms)):
        ct_groups.setdefault(c, []).append((d, idx_i))

    pred_sm = np.zeros((len(id_map), K_out), dtype=np.float64)
    for tc in id_map["cell_type"].unique():
        q_pos = np.where(id_map["cell_type"].values == tc)[0]
        q_sms = [sm2i[d] for d in id_map["sm_name"].values[q_pos]]
        rows = ct_groups.get(tc, [])
        if len(rows) >= 2:
            tr_sms = [sm2i[d] for d, _ in rows]
            tr_idx = [ii for _, ii in rows]
            K_tt = K_drug[np.ix_(tr_sms, tr_sms)]
            K_qt = K_drug[np.ix_(q_sms, tr_sms)]
            Y_tr_b = Z_obs[tr_idx]
            mu_b = Y_tr_b.mean(axis=0)
            p_b = np.zeros((len(q_pos), K_out), dtype=np.float64)
            for lam in (0.15, 0.60, 2.0):
                alpha = np.linalg.solve(K_tt + lam * np.eye(len(rows)), Y_tr_b - mu_b)
                p_b += (mu_b + K_qt @ alpha) / 3.0
            pred_sm[q_pos] = p_b
        else:
            pred_sm[q_pos] = global_mean_z

    return _inv_probit_pca(0.36 * pred_ct + 0.64 * pred_sm, scaler, pca, use_probit, clip_de)


# ---------------- Expert 2: Unbiased Two-Way ANOVA PowerTucker-SVD ----------------

def _expert_power_tucker_svd(
    ctx: dict, id_map: pd.DataFrame, scaler: StandardScaler, pca: PCA, Z_obs: np.ndarray,
    use_probit: bool, clip_de: float | None,
) -> np.ndarray:
    C, D, K = len(ctx["all_cts"]), len(ctx["all_drugs"]), Z_obs.shape[1]
    ct2i, sm2i = ctx["ct2i"], ctx["sm2i"]

    T_obs = np.zeros((C, D, K), dtype=np.float64)
    M_obs = np.zeros((C, D), dtype=bool)
    for r, (c, d) in enumerate(zip(ctx["obs_cts"], ctx["obs_sms"])):
        ci, di = ct2i[c], sm2i[d]
        T_obs[ci, di] = Z_obs[r]
        M_obs[ci, di] = True

    train_ci = [ct2i[c] for c in ctx["train_cts"]]
    anchor_di = [sm2i[d] for d in ctx["anchor_drugs"]]

    g_mu = Z_obs.mean(axis=0)
    ct_eff = np.zeros((C, K), dtype=np.float64)
    for ci in range(C):
        m_a = [di for di in anchor_di if M_obs[ci, di]]
        if m_a:
            ct_eff[ci] = T_obs[ci, m_a].mean(axis=0)
        elif M_obs[ci].any():
            ct_eff[ci] = T_obs[ci, M_obs[ci]].mean(axis=0)
        else:
            ct_eff[ci] = g_mu

    sm_delta = np.zeros((D, K), dtype=np.float64)
    for di in range(D):
        m_c = [ci for ci in train_ci if M_obs[ci, di]]
        if not m_c:
            m_c = [ci for ci in range(C) if M_obs[ci, di]]
        if m_c:
            raw_delta = np.mean([T_obs[ci, di] - ct_eff[ci] for ci in m_c], axis=0)
            sm_delta[di] = (len(m_c) / (len(m_c) + 0.5)) * raw_delta

    T_base = ct_eff[:, None, :] + sm_delta[None, :, :]
    R_cur = np.where(M_obs[:, :, None], T_obs - T_base, 0.0)
    K_chem = ctx["K_chem"]
    W_chem = K_chem / np.maximum(K_chem.sum(axis=1, keepdims=True), 1e-8)

    r_ct = min(4, max(2, C - 1))
    r_sm = min(18, max(4, len(anchor_di)))

    for _ in range(28):
        M1 = R_cur.reshape(C, D * K)
        U1, s1, Vt1 = np.linalg.svd(M1, full_matrices=False)
        tau1 = 0.22 * s1[0] if len(s1) > 0 else 0.0
        s1_sh = np.maximum(s1 - tau1, 0.0)
        s1_sh[r_ct:] = 0.0
        R1 = ((U1 * s1_sh[None, :]) @ Vt1).reshape(C, D, K)

        M2 = np.transpose(R1, (1, 0, 2)).reshape(D, C * K)
        U2, s2, Vt2 = np.linalg.svd(M2, full_matrices=False)
        tau2 = 0.14 * s2[0] if len(s2) > 0 else 0.0
        s2_sh = np.maximum(s2 - tau2, 0.0)
        s2_sh[r_sm:] = 0.0
        M2_hat = (U2 * s2_sh[None, :]) @ Vt2
        M2_hat = 0.95 * M2_hat + 0.05 * (W_chem @ M2_hat)
        R_hat = np.transpose(M2_hat.reshape(D, C, K), (1, 0, 2))
        R_cur = np.where(M_obs[:, :, None], T_obs - T_base, R_hat)

    T_final = T_base + R_cur
    Z_pred = np.vstack([T_final[ct2i[c], sm2i[d]] for c, d in zip(id_map["cell_type"].values, id_map["sm_name"].values)])
    return _inv_probit_pca(Z_pred, scaler, pca, use_probit, clip_de)


# ---------------- Expert 3: Scale & Mixture Augmented Chem-KNN ----------------

def _expert_chem_aug_knn(
    ctx: dict, id_map: pd.DataFrame, scaler: StandardScaler, pca: PCA, Z_obs: np.ndarray,
    use_probit: bool, clip_de: float | None,
) -> np.ndarray:
    K_out = Z_obs.shape[1]
    k_in = min(8, K_out)
    obs_cts, obs_sms = ctx["obs_cts"], ctx["obs_sms"]
    train_cts, anchor_drugs = ctx["train_cts"], ctx["anchor_drugs"]
    sm2i, Z_chem = ctx["sm2i"], ctx["Z_chem"]

    Z_df = pd.DataFrame(Z_obs, index=pd.MultiIndex.from_arrays([obs_cts, obs_sms], names=["cell_type", "sm_name"]))
    aug_parts = [Z_df]

    for ct1 in train_cts:
        if ct1 in Z_df.index.get_level_values("cell_type"):
            sub = Z_df.xs(ct1, level="cell_type")
            for f in (0.65, 0.78, 0.90, 1.12, 1.25, 1.40):
                aug_parts.append(pd.concat([sub * f], keys=[f"{ct1}|||SCALE|||{f}"], names=["cell_type"]))

    for sm1 in anchor_drugs:
        if sm1 in Z_df.index.get_level_values("sm_name"):
            sub = Z_df.xs(sm1, level="sm_name")
            for f in (0.65, 0.78, 0.90, 1.12, 1.25, 1.40):
                aug_parts.append(
                    pd.concat([sub * f], keys=[f"{sm1}|||SCALE|||{f}"], names=["sm_name"]).reorder_levels(["cell_type", "sm_name"])
                )

    pres_anc = [d for d in anchor_drugs if d in Z_df.index.get_level_values("sm_name")]
    if len(pres_anc) > 24:
        anc_norms = [(float(np.linalg.norm(Z_df.xs(d, level="sm_name").values)), d) for d in pres_anc]
        anc_norms.sort(key=lambda x: (-x[0], x[1]))
        pres_anc = [d for _, d in anc_norms[:24]]
    for d1, d2 in combinations(pres_anc, 2):
        s1 = Z_df.xs(d1, level="sm_name")
        s2 = Z_df.xs(d2, level="sm_name")
        common = s1.index.intersection(s2.index)
        if len(common) >= 2:
            m1 = (2.0 * s1.loc[common] + s2.loc[common]) / 3.0
            m2 = (s1.loc[common] + 2.0 * s2.loc[common]) / 3.0
            aug_parts.append(pd.concat([m1], keys=[f"{d1}|||MIX_A|||{d2}"], names=["sm_name"]).reorder_levels(["cell_type", "sm_name"]))
            aug_parts.append(pd.concat([m2], keys=[f"{d1}|||MIX_B|||{d2}"], names=["sm_name"]).reorder_levels(["cell_type", "sm_name"]))

    Z_aug = pd.concat(aug_parts, axis=0)
    idx_f = Z_aug.index.to_frame(index=False)
    Z_in = Z_aug.iloc[:, :k_in]

    X_ct = Z_in[idx_f["sm_name"].isin(anchor_drugs).values].unstack("sm_name")
    X_ct = X_ct.fillna(X_ct.mean()).fillna(0.0)
    global_mu = Z_obs.mean(axis=0)
    pred_ct = np.zeros((len(id_map), K_out), dtype=np.float64)
    for i, (tc, td) in enumerate(zip(id_map["cell_type"].values, id_map["sm_name"].values)):
        sub_y = Z_aug[idx_f["sm_name"].values == td]
        if len(sub_y) >= 1 and tc in X_ct.index:
            cts_y = sub_y.index.get_level_values("cell_type")
            valid_m = cts_y.isin(X_ct.index)
            if valid_m.sum() >= 1:
                mdl = KNeighborsRegressor(n_neighbors=min(7, int(valid_m.sum())), weights="distance")
                mdl.fit(X_ct.loc[cts_y[valid_m]].values, sub_y.values[valid_m])
                pred_ct[i] = mdl.predict(X_ct.loc[[tc]].values)[0]
                continue
        pred_ct[i] = global_mu

    X_sm_raw = Z_in[idx_f["cell_type"].isin(train_cts).values].unstack("cell_type")
    X_sm_raw = X_sm_raw.fillna(X_sm_raw.mean()).fillna(0.0)
    chem_d = Z_chem.shape[1]
    chem_map = {d: Z_chem[sm2i[d]] for d in ctx["all_drugs"]}
    chem_rows = np.zeros((len(X_sm_raw), chem_d), dtype=np.float64)
    for ri, nm in enumerate(X_sm_raw.index):
        if nm in chem_map:
            chem_rows[ri] = chem_map[nm]
        elif "|||SCALE|||" in nm:
            base = nm.split("|||SCALE|||")[0]
            if base in chem_map:
                chem_rows[ri] = chem_map[base]
        elif "|||MIX_A|||" in nm:
            parts = nm.split("|||MIX_A|||")
            if len(parts) == 2 and parts[0] in chem_map and parts[1] in chem_map:
                chem_rows[ri] = (2.0 / 3.0) * chem_map[parts[0]] + (1.0 / 3.0) * chem_map[parts[1]]
        elif "|||MIX_B|||" in nm:
            parts = nm.split("|||MIX_B|||")
            if len(parts) == 2 and parts[0] in chem_map and parts[1] in chem_map:
                chem_rows[ri] = (1.0 / 3.0) * chem_map[parts[0]] + (2.0 / 3.0) * chem_map[parts[1]]

    X_sm_s = StandardScaler().fit_transform(X_sm_raw.values)
    X_sm_comb = pd.DataFrame(np.hstack([X_sm_s, 0.35 * chem_rows]), index=X_sm_raw.index)

    pred_sm = np.zeros((len(id_map), K_out), dtype=np.float64)
    for tc in id_map["cell_type"].unique():
        q_pos = np.where(id_map["cell_type"].values == tc)[0]
        sub_y = Z_aug[idx_f["cell_type"].values == tc]
        sms_y = sub_y.index.get_level_values("sm_name")
        valid_m = sms_y.isin(X_sm_comb.index)
        if valid_m.sum() >= 1:
            mdl = KNeighborsRegressor(n_neighbors=min(9, int(valid_m.sum())), weights="distance", p=1)
            mdl.fit(X_sm_comb.loc[sms_y[valid_m]].values, sub_y.values[valid_m])
            for qp in q_pos:
                td = id_map["sm_name"].values[qp]
                pred_sm[qp] = mdl.predict(X_sm_comb.loc[[td]].values)[0] if td in X_sm_comb.index else global_mu
        else:
            pred_sm[q_pos] = global_mu

    return _inv_probit_pca(0.32 * pred_ct + 0.68 * pred_sm, scaler, pca, use_probit, clip_de)


# ---------------- Covariate-Matched Features & Expert 4 (ExtraTrees) ----------------

def _build_covmatched_features(ctx: dict, id_map: pd.DataFrame, Z_obs: np.ndarray, k_feat: int = 32) -> tuple[np.ndarray, np.ndarray]:
    kf = min(k_feat, Z_obs.shape[1])
    Zf = pd.DataFrame(
        Z_obs[:, :kf],
        index=pd.MultiIndex.from_arrays([ctx["obs_cts"], ctx["obs_sms"]], names=["cell_type", "sm_name"]),
    )
    anchor_drugs, train_cts = ctx["anchor_drugs"], ctx["train_cts"]
    all_cts, all_drugs = ctx["all_cts"], ctx["all_drugs"]

    Z_anc = Zf[np.isin(ctx["obs_sms"], anchor_drugs)]
    ct_mean = Z_anc.groupby("cell_type").mean().reindex(all_cts)
    ct_mean = ct_mean.fillna(ct_mean.mean()).fillna(0.0)
    ct_std = Z_anc.groupby("cell_type").std().reindex(all_cts).fillna(0.0)

    Z_trc = Zf[np.isin(ctx["obs_cts"], train_cts)]
    sm_mean = Z_trc.groupby("sm_name").mean().reindex(all_drugs)
    sm_mean = sm_mean.fillna(sm_mean.mean()).fillna(0.0)
    sm_med = Z_trc.groupby("sm_name").median().reindex(all_drugs).fillna(sm_mean).fillna(0.0)
    sm_std = Z_trc.groupby("sm_name").std().reindex(all_drugs).fillna(0.0)

    if ctx["L_aligned"] is not None and ctx["L_aligned"].shape[0] >= 4:
        kl = max(1, min(16, ctx["L_aligned"].shape[0] - 1, ctx["L_aligned"].shape[1] - 1))
        Zl = PCA(n_components=kl, svd_solver="full", random_state=0).fit_transform(
            StandardScaler().fit_transform(ctx["L_aligned"])
        )
        Zl_df = pd.DataFrame(Zl, index=Zf.index)
        sm_lfc = Zl_df[np.isin(ctx["obs_cts"], train_cts)].groupby("sm_name").mean().reindex(all_drugs).fillna(0.0)
    else:
        sm_lfc = pd.DataFrame(np.zeros((len(all_drugs), 1), dtype=np.float64), index=all_drugs)

    Z_chem_df = pd.DataFrame(ctx["Z_chem"], index=all_drugs)

    def _assemble(cts_arr, sms_arr) -> np.ndarray:
        cm = ct_mean.reindex(cts_arr).values
        cs = ct_std.reindex(cts_arr).values
        sm = sm_mean.reindex(sms_arr).values
        sd = sm_med.reindex(sms_arr).values
        ss = sm_std.reindex(sms_arr).values
        sl = sm_lfc.reindex(sms_arr).values
        sc = Z_chem_df.reindex(sms_arr).values
        pw = np.array([ctx["ct_power"].get(c, 1.0) for c in cts_arr], dtype=np.float64)[:, None]
        return np.hstack([cm, cs, sm, sd, ss, sm * pw, cm * sm, sl, sc, pw]).astype(np.float32)

    X_tr = _assemble(ctx["obs_cts"], ctx["obs_sms"])
    X_te = _assemble(id_map["cell_type"].values, id_map["sm_name"].values)
    sc_x = StandardScaler()
    return sc_x.fit_transform(X_tr).astype(np.float32), sc_x.transform(X_te).astype(np.float32)


def _expert_extratrees(
    scaler: StandardScaler, pca: PCA, Z_obs: np.ndarray, X_tr: np.ndarray, X_te: np.ndarray,
    use_probit: bool, clip_de: float | None, n_trees: int = 600, seed: int = 0,
) -> np.ndarray:
    mdl = ExtraTreesRegressor(n_estimators=n_trees, max_features=0.25, min_samples_leaf=2, n_jobs=4, random_state=seed)
    mdl.fit(X_tr, Z_obs)
    return _inv_probit_pca(mdl.predict(X_te), scaler, pca, use_probit, clip_de)


# ---------------- Experts 5 & 6: Bilinear-Gated DirectMetric-ResMLP (+ Stage-2 PL) ----------------

class _FactorizedResMLP(nn.Module):
    def __init__(self, d_in: int, n_ct: int, n_sm: int, d_out: int, hidden: int = 384, dropout: float = 0.30):
        super().__init__()
        self.ct_emb = nn.Embedding(n_ct, 32)
        self.sm_emb = nn.Embedding(n_sm, 48)
        self.ct_gate = nn.Linear(32, 48)
        d_tot = d_in + 32 + 48 + 48
        self.in_proj = nn.Sequential(
            nn.Linear(d_tot, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU(),
            nn.Dropout(dropout * 0.7), nn.Linear(hidden // 2, d_out),
        )
        self.skip = nn.Linear(d_tot, d_out)

    def forward(self, x: torch.Tensor, ct_id: torch.Tensor, sm_id: torch.Tensor) -> torch.Tensor:
        ec = self.ct_emb(ct_id)
        es = self.sm_emb(sm_id)
        inter = torch.tanh(self.ct_gate(ec)) * es
        inp = torch.cat([x, ec, es, inter], dim=-1)
        h = self.in_proj(inp)
        h = F.gelu(h + self.block1(h))
        return self.block2(h) + 0.15 * self.skip(inp)


def _exact_multi_metric_loss(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    diff = y_true - y_pred
    mrrmse = torch.sqrt(torch.mean(diff * diff, dim=1) + 1e-8).mean()
    mmae = torch.mean(torch.abs(diff), dim=1).mean()
    cos = F.cosine_similarity(y_true, y_pred, dim=1, eps=1e-8).mean()
    return 0.60 * mrrmse + 0.25 * mmae + 0.15 * (1.0 - cos)


def _train_direct_metric_mlp_ensemble(
    X_tr: np.ndarray, ct_tr: np.ndarray, sm_tr: np.ndarray, Y_tr_raw: np.ndarray,
    X_te: np.ndarray, ct_te: np.ndarray, sm_te: np.ndarray,
    n_ct: int, n_sm: int, pseudo_y_te: np.ndarray | None = None,
    n_seeds: int = 4, epochs: int = 140, clip_de: float | None = 4.0,
    seed: int = 0, device: str = "cpu",
) -> np.ndarray:
    n_tr, G = Y_tr_raw.shape
    k_out = max(1, min(192, n_tr - 1, G - 1))
    y_mean = Y_tr_raw.mean(axis=0).astype(np.float32)
    Yc = (Y_tr_raw - y_mean[None, :]).astype(np.float32)
    svd = TruncatedSVD(n_components=k_out, random_state=seed)
    svd.fit(Yc)
    V_t = torch.from_numpy(svd.components_.astype(np.float32)).to(device)
    y_mu_t = torch.from_numpy(y_mean).to(device)

    X_t = torch.from_numpy(X_tr).to(device)
    ct_t = torch.from_numpy(ct_tr.astype(np.int64)).to(device)
    sm_t = torch.from_numpy(sm_tr.astype(np.int64)).to(device)
    Y_t = torch.from_numpy(Y_tr_raw.astype(np.float32)).to(device)

    X_q = torch.from_numpy(X_te).to(device)
    ct_q = torch.from_numpy(ct_te.astype(np.int64)).to(device)
    sm_q = torch.from_numpy(sm_te.astype(np.int64)).to(device)
    if pseudo_y_te is not None:
        Y_q_ps = torch.from_numpy(pseudo_y_te.astype(np.float32)).to(device)

    preds_all = []
    bs = 128
    for s_i in range(max(1, n_seeds)):
        torch.manual_seed(seed + 101 * s_i)
        np.random.seed(seed + 101 * s_i)
        mdl = _FactorizedResMLP(X_tr.shape[1], n_ct, n_sm, k_out, hidden=384, dropout=0.30).to(device)
        opt = torch.optim.AdamW(mdl.parameters(), lr=1.8e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-4)

        swa_pred = np.zeros((len(X_te), G), dtype=np.float64)
        swa_cnt = 0
        swa_start = max(1, int(epochs * 0.72))

        for ep in range(1, max(1, epochs) + 1):
            mdl.train()
            perm = torch.randperm(n_tr, device=device)
            for s in range(0, n_tr, bs):
                idx = perm[s : s + bs]
                xb, ctb, smb, yb = X_t[idx], ct_t[idx], sm_t[idx], Y_t[idx]
                opt.zero_grad(set_to_none=True)
                z_hat = mdl(xb + 0.05 * torch.randn_like(xb), ctb, smb)
                y_hat = y_mu_t + z_hat @ V_t
                loss = _exact_multi_metric_loss(yb, y_hat)
                if pseudo_y_te is not None and len(X_te) > 0:
                    q_idx = torch.randint(0, len(X_te), (min(32, len(X_te)),), device=device)
                    zq = mdl(X_q[q_idx] + 0.03 * torch.randn_like(X_q[q_idx]), ct_q[q_idx], sm_q[q_idx])
                    loss = loss + 0.25 * _exact_multi_metric_loss(Y_q_ps[q_idx], y_mu_t + zq @ V_t)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= swa_start and (ep % 4 == 0 or ep == epochs):
                mdl.eval()
                with torch.no_grad():
                    yq = (y_mu_t + mdl(X_q, ct_q, sm_q) @ V_t).cpu().numpy().astype(np.float64)
                    if clip_de is not None:
                        yq = np.clip(yq, -clip_de, clip_de)
                    swa_pred += yq
                    swa_cnt += 1

        preds_all.append(swa_pred / max(swa_cnt, 1))
    return np.mean(preds_all, axis=0)


# ---------------- Main Pipeline ----------------

def fit_predict_power_tensor_chem(
    de_train: ad.AnnData,
    id_map: pd.DataFrame,
    layer: str = "clipped_sign_log10_pval",
    n_pca: int = 72,
    n_mlp_seeds: int = 4,
    mlp_epochs: int = 140,
    n_trees: int = 600,
    use_pseudolabel: bool = True,
    skip_internal_cv: bool = False,
    seed: int = 0,
) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    genes = list(de_train.var_names)
    X_mat = de_train.layers[layer]
    if sp.issparse(X_mat):
        X_mat = X_mat.toarray()
    idx = pd.MultiIndex.from_arrays(
        [de_train.obs["cell_type"].astype(str).values, de_train.obs["sm_name"].astype(str).values],
        names=["cell_type", "sm_name"],
    )
    Y_df = pd.DataFrame(np.asarray(X_mat, dtype=np.float64), index=idx, columns=genes)

    logfc_df = None
    if "logFC" in de_train.layers:
        L_mat = de_train.layers["logFC"]
        if sp.issparse(L_mat):
            L_mat = L_mat.toarray()
        logfc_df = pd.DataFrame(np.asarray(L_mat, dtype=np.float64), index=idx, columns=genes)

    sc_obs = de_train.uns.get("single_cell_obs", None)
    sm_to_smiles = {}
    if "SMILES" in de_train.obs.columns:
        for d, sm in zip(de_train.obs["sm_name"].astype(str), de_train.obs["SMILES"].astype(str)):
            sm_to_smiles[d] = sm

    use_probit = layer in ("clipped_sign_log10_pval", "sign_log10_pval")
    clip_de = 4.0 if layer == "clipped_sign_log10_pval" else None

    def _fit_experts(tr_df, q_id, lfc_sub, n_sd, n_ep):
        ctx = _extract_context(tr_df, q_id, logfc_df=lfc_sub, sc_obs=sc_obs, sm_to_smiles=sm_to_smiles, use_probit=use_probit, seed=seed)
        sc_p, pca_p, Z_obs = _fit_probit_pca(ctx["Yt"], n_comp=n_pca, seed=seed)
        p1 = _expert_anchor_bilinear_ridge(ctx, q_id, sc_p, pca_p, Z_obs, use_probit, clip_de)
        p2 = _expert_power_tucker_svd(ctx, q_id, sc_p, pca_p, Z_obs, use_probit, clip_de)
        p3 = _expert_chem_aug_knn(ctx, q_id, sc_p, pca_p, Z_obs, use_probit, clip_de)
        X_tr, X_te = _build_covmatched_features(ctx, q_id, Z_obs, k_feat=32)
        p4 = _expert_extratrees(sc_p, pca_p, Z_obs, X_tr, X_te, use_probit, clip_de, n_trees=n_trees, seed=seed)

        ct2i, sm2i = ctx["ct2i"], ctx["sm2i"]
        ct_tr = np.array([ct2i[c] for c in ctx["obs_cts"]], dtype=np.int64)
        sm_tr = np.array([sm2i[d] for d in ctx["obs_sms"]], dtype=np.int64)
        ct_te = np.array([ct2i[c] for c in q_id["cell_type"].values], dtype=np.int64)
        sm_te = np.array([sm2i[d] for d in q_id["sm_name"].values], dtype=np.int64)

        p5_base = _train_direct_metric_mlp_ensemble(
            X_tr, ct_tr, sm_tr, ctx["Y_raw"], X_te, ct_te, sm_te,
            n_ct=len(ctx["all_cts"]), n_sm=len(ctx["all_drugs"]),
            pseudo_y_te=None, n_seeds=n_sd, epochs=n_ep, clip_de=clip_de, seed=seed, device=device,
        )
        exps = {
            "anchor_bilinear_ridge": p1,
            "power_tucker_svd": p2,
            "chem_aug_knn": p3,
            "covmatched_extratrees": p4,
            "direct_metric_resmlp": p5_base,
        }
        if use_pseudolabel:
            pseudo_y = 0.24 * p1 + 0.16 * p2 + 0.10 * p3 + 0.15 * p4 + 0.35 * p5_base
            exps["direct_metric_resmlp_pl"] = _train_direct_metric_mlp_ensemble(
                X_tr, ct_tr, sm_tr, ctx["Y_raw"], X_te, ct_te, sm_te,
                n_ct=len(ctx["all_cts"]), n_sm=len(ctx["all_drugs"]),
                pseudo_y_te=pseudo_y, n_seeds=n_sd, epochs=n_ep, clip_de=clip_de, seed=seed + 777, device=device,
            )
        return exps

    test_cts = set(id_map["cell_type"].astype(str).unique())
    all_cts = sorted(de_train.obs["cell_type"].astype(str).unique())
    train_cts = [c for c in all_cts if c not in test_cts]
    ct_by_sm = de_train.obs.groupby("sm_name", observed=True)["cell_type"].apply(lambda s: set(s.astype(str))).to_dict()
    anchor_set = {sm for sm, cts in ct_by_sm.items() if any(c in test_cts for c in cts)}

    oof_true_list = []
    oof_exp_lists: dict[str, list[np.ndarray]] = {}
    obs_cts = de_train.obs["cell_type"].astype(str).values
    obs_sms = de_train.obs["sm_name"].astype(str).values
    cv_seeds = max(1, n_mlp_seeds // 2)
    cv_epochs = max(10, int(mlp_epochs * 0.65))

    for val_ct in ([] if skip_internal_cv else train_cts):
        va_mask = (obs_cts == val_ct) & (~np.isin(obs_sms, list(anchor_set)))
        if int(va_mask.sum()) < 5 or int((~va_mask).sum()) < 10:
            continue
        tr_df, va_df = Y_df.iloc[~va_mask], Y_df.iloc[va_mask]
        va_id = va_df.index.to_frame(index=False)
        lfc_tr = logfc_df.iloc[~va_mask] if logfc_df is not None else None
        exp_va = _fit_experts(tr_df, va_id, lfc_tr, cv_seeds, cv_epochs)
        oof_true_list.append(va_df.values)
        for k, v in exp_va.items():
            oof_exp_lists.setdefault(k, []).append(v)

    test_ct_list = sorted(test_cts)
    if test_ct_list and not skip_internal_cv:
        sets_tc = [set(obs_sms[obs_cts == tc]) for tc in test_ct_list if (obs_cts == tc).any()]
        shared_test_sms = sorted(set.intersection(*sets_tc)) if sets_tc else []
        if len(shared_test_sms) >= 24:
            rng_cv = np.random.default_rng(seed + 13)
            perm_sms = rng_cv.permutation(shared_test_sms)
            for fold_k in range(2):
                val_sms = set(perm_sms[fold_k::2])
                va_mask = np.isin(obs_cts, test_ct_list) & np.isin(obs_sms, list(val_sms))
                if int(va_mask.sum()) < 5 or int((~va_mask).sum()) < 10:
                    continue
                tr_df, va_df = Y_df.iloc[~va_mask], Y_df.iloc[va_mask]
                va_id = va_df.index.to_frame(index=False)
                lfc_tr = logfc_df.iloc[~va_mask] if logfc_df is not None else None
                exp_va = _fit_experts(tr_df, va_id, lfc_tr, cv_seeds, cv_epochs)
                oof_true_list.append(va_df.values)
                for k, v in exp_va.items():
                    oof_exp_lists.setdefault(k, []).append(v)

    exp_names = sorted(oof_exp_lists.keys())
    if oof_true_list and exp_names:
        Y_oof = np.vstack(oof_true_list)
        P_oof = [np.vstack(oof_exp_lists[k]) for k in exp_names]
        n_e = len(exp_names)
        exp_errs = np.array([_rowwise_mrrmse(Y_oof, pi) for pi in P_oof], dtype=np.float64)

        def _obj(params):
            w_raw = np.exp(params[:n_e] - np.max(params[:n_e]))
            w = w_raw / w_raw.sum()
            scale = float(np.clip(params[n_e], 0.85, 1.22))
            pred = sum(wi * pi for wi, pi in zip(w, P_oof)) * scale
            if clip_de is not None:
                pred = np.clip(pred, -clip_de, clip_de)
            reg = 0.008 * float(np.sum((w - 1.0 / n_e) ** 2)) + 0.005 * ((scale - 1.0) ** 2)
            return _composite_objective(Y_oof, pred) + reg

        bounds = [(-4.0, 4.0)] * n_e + [(0.85, 1.22)]
        init_logits = np.clip(-12.0 * (exp_errs - exp_errs.min()), -3.5, 3.5)
        best_res = None
        for x0 in (np.append(np.zeros(n_e), 1.05), np.append(init_logits, 1.06)):
            res_opt = minimize(_obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80})
            if best_res is None or res_opt.fun < best_res.fun:
                best_res = res_opt
        w_raw = np.exp(best_res.x[:n_e] - np.max(best_res.x[:n_e]))
        weights = w_raw / w_raw.sum()
        best_scale = float(np.clip(best_res.x[n_e], 0.85, 1.22))
    else:
        weights = None
        best_scale = 1.0

    id_clean = id_map[["cell_type", "sm_name"]].copy()
    id_clean["cell_type"] = id_clean["cell_type"].astype(str)
    id_clean["sm_name"] = id_clean["sm_name"].astype(str)
    test_experts = _fit_experts(Y_df, id_clean, logfc_df, n_mlp_seeds, mlp_epochs)
    if not exp_names:
        exp_names = sorted(test_experts.keys())
        weights = np.ones(len(exp_names)) / len(exp_names)

    final_pred = sum(float(wi) * test_experts[k] for wi, k in zip(weights, exp_names)) * best_scale
    if clip_de is not None:
        final_pred = np.clip(final_pred, -clip_de, clip_de)
    print(
        f"[power_tensor_chem] weights={dict(zip(exp_names, np.round(weights, 4).tolist()))} scale={best_scale:.4f}",
        flush=True,
    )
    return final_pred.astype(np.float64)


def main():
    print("Loading data...", flush=True)
    de_train = ad.read_h5ad(par["de_train"])
    id_map = pd.read_csv(par["id_map"])
    genes = list(de_train.var_names)

    preds = fit_predict_power_tensor_chem(
        de_train=de_train,
        id_map=id_map,
        layer=par["layer"],
        n_pca=int(par["n_pca"]),
        n_mlp_seeds=int(par["n_mlp_seeds"]),
        mlp_epochs=int(par["mlp_epochs"]),
        n_trees=int(par["n_trees"]),
        use_pseudolabel=bool(par["use_pseudolabel"]),
        skip_internal_cv=bool(par["skip_internal_cv"]),
        seed=int(par["seed"]),
    )

    print("Writing output...", flush=True)
    obs_idx = pd.Index(id_map["id"].astype(str)) if "id" in id_map.columns else pd.Index(id_map.index.astype(str))
    output = ad.AnnData(
        layers={"prediction": preds.astype(np.float64)},
        obs=pd.DataFrame(index=obs_idx),
        var=pd.DataFrame(index=genes),
        uns={
            "dataset_id": de_train.uns["dataset_id"],
            "method_id": meta["name"],
        },
    )
    output.write_h5ad(par["output"], compression="gzip")
    print("Done!", flush=True)


if __name__ == "__main__":
    main()
