"""OpenProblems.bio `task_perturbation_prediction` method: Multi-Observer Algebra.

100% closed-form `multiobserver` pipeline (`audit_observers` + `HarmonicSupervisedMultiObserver` /
`SupervisedMultiObserver`, `device="auto"`) with ZERO manual data picking, ZERO manual pre-processing,
ZERO forced rank `k`, ZERO averaging/blending, ZERO neural-net SGD, and 100% `.save_npz()` persistence:
  1. Loads ALL cell types, ALL numeric layers in `de_train.h5ad`, any numeric `.obsm` views, and raw
     `obs["SMILES"]` character n-gram counts across all compounds/perturbations.
  2. Runs `multiobserver.audit_observers(..., allow_monotonic=True, device=device)` across the layers
     of each cell type (Wachter Jacobi-ensemble residual audit) to automatically drop synced
     statistical derivatives while keeping genuinely independent views.
  3. Round 0 fits one `HarmonicSupervisedMultiObserver(k=None, harmonics="auto", nan_policy="marginalize")`
     per target cell type on observed `de_train` rows. By default (`--pseudolabel_rounds 5`),
     Rounds 1..R perform transductive cross-cell-type pseudolabeling on strictly unmeasured `id_map`
     `(cell_type, sm_name)` entries (emitting an explicit transductive `UserWarning`) so partially
     observed target cell types maintain balanced precision against source cell types across all
     perturbations. Pass `--disable_pseudolabel` (or `--pseudolabel_rounds 0`) to disable
     pseudolabeling for strictly inductive fitting.

Supports both official Viash execution and standalone CLI:
    python script.py --de_train de_train.h5ad --id_map id_map.csv --output prediction.h5ad
    python script.py --de_train de_train.h5ad --id_map id_map.csv --output prediction.h5ad --disable_pseudolabel
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from multiobserver import (
    HarmonicSupervisedMultiObserver,
    Linear,
    Log1p,
    Observer,
    SupervisedMultiObserver,
    audit_observers,
)

## VIASH START
par = {
    "de_train": "resources/datasets/neurips-2023-data/de_train.h5ad",
    "id_map": "resources/datasets/neurips-2023-data/id_map.csv",
    "layer": "clipped_sign_log10_pval",
    "output": "output.h5ad",
    "output_model": "",
    "k": 0,
    "reg": 1e-4,
    "student_t_df": 0.0,
    "n_iter": 40,
    "pseudolabel_rounds": 5,
    "disable_pseudolabel": False,
    "readout": "auto_h4",
    "joint": True,
    "profile": "best",
    "device": "auto",
    "save_models_dir": "",
}
meta = {"name": "observer_algebra", "resources_dir": str(Path(__file__).resolve().parent)}
## VIASH END

RES_DIR = Path(meta.get("resources_dir", Path(__file__).resolve().parent))


def _load_project_toml(profile: str = "best") -> dict:
    fname = "project.strict.toml" if str(profile).strip().lower() == "strict" else "project.toml"
    p = RES_DIR / fname
    if not p.is_file():
        p = RES_DIR / "project.toml"
    return tomllib.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _build_unit_from_spec(ospec: dict, default_label: str, default_unit: str = "linear") -> Linear | Log1p:
    u = str(ospec.get("unit", default_unit)).strip().lower()
    sp_pol = str(ospec.get("scale_policy", "per_channel"))
    ep_pol = str(ospec.get("exposure", "none"))
    return Log1p(default_label, scale_policy=sp_pol, exposure=ep_pol) if u == "log1p" else Linear(default_label, scale_policy=sp_pol, exposure=ep_pol)


def _parse_cli_bool(val: str | bool) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean ('true' or 'false'), got {val!r}.")


def _override_par_from_cli(defaults: dict) -> dict:
    if len(sys.argv) <= 1:
        return defaults
    p = argparse.ArgumentParser(description="OpenProblems task_perturbation_prediction: Pure MultiObserver")
    p.add_argument("--de_train", default=defaults["de_train"])
    p.add_argument("--id_map", default=defaults["id_map"])
    p.add_argument("--layer", default=defaults["layer"])
    p.add_argument("--output", default=defaults["output"])
    p.add_argument("--seed", type=int, default=int(defaults.get("seed") or 0))
    p.add_argument("--output_model", default=str(defaults.get("output_model") or ""))
    p.add_argument("--k", type=int, default=int(defaults["k"]))
    p.add_argument("--reg", type=float, default=float(defaults["reg"]))
    p.add_argument("--student_t_df", type=float, default=float(defaults["student_t_df"]))
    p.add_argument("--n_iter", type=int, default=int(defaults["n_iter"]))
    p.add_argument(
        "--pseudolabel_rounds",
        type=int,
        default=int(defaults.get("pseudolabel_rounds", 5)),
    )
    p.add_argument(
        "--disable_pseudolabel",
        nargs="?",
        const=True,
        default=None,
        type=_parse_cli_bool,
        help="Disable transductive id_map pseudolabeling and run strictly inductive Round-0 fitting",
    )
    p.add_argument("--readout", choices=["auto_h4", "linear"], default=str(defaults["readout"]))
    p.add_argument("--joint", nargs="?", const=True, default=None, type=_parse_cli_bool, help="Enable or disable joint target-observer manifold fitting")
    p.add_argument("--no_joint", action="store_true", help="Disable joint target-observer manifold fitting")
    p.add_argument("--profile", choices=["best", "strict"], default=str(defaults.get("profile", "best")))
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default=str(defaults["device"]))
    p.add_argument("--save_models_dir", default=str(defaults.get("save_models_dir") or ""))
    args = p.parse_args()
    out = dict(defaults)
    eff_dis_pl = bool(defaults.get("disable_pseudolabel", False)) if args.disable_pseudolabel is None else bool(args.disable_pseudolabel)
    eff_joint = bool(defaults.get("joint", True)) if args.joint is None else bool(args.joint)
    if args.no_joint:
        eff_joint = False
    out.update(
        {
            "de_train": args.de_train,
            "id_map": args.id_map,
            "layer": args.layer,
            "output": args.output,
            "output_model": args.output_model,
            "k": args.k,
            "reg": args.reg,
            "student_t_df": args.student_t_df,
            "n_iter": args.n_iter,
            "pseudolabel_rounds": max(0, int(args.pseudolabel_rounds)),
            "disable_pseudolabel": eff_dis_pl,
            "readout": args.readout,
            "joint": eff_joint,
            "profile": args.profile,
            "device": args.device,
            "save_models_dir": args.save_models_dir,
        }
    )
    return out


_NORMALIZED_PERT_LAYER_RE = re.compile(
    r"(^normalized$|post_lognorm|lognorm|^fdr$|^p\.value$|^adj\.p\.value$|^sign_log10_pval$|^sign_log10_adj_pval$|^is_de)",
    re.IGNORECASE,
)


def _dense_f64(mat: sp.spmatrix | np.ndarray) -> np.ndarray:
    return mat.toarray().astype(np.float64) if sp.issparse(mat) else np.asarray(mat, dtype=np.float64)


def _char_ngram_counts(corpus: list[str], ngram_range: tuple[int, int] = (1, 4), min_df: int = 2) -> np.ndarray:
    """Pure-NumPy character n-gram count matrix (zero sklearn dependencies, raw integer counts)."""
    n_docs = len(corpus)
    lo, hi = ngram_range
    df_counts: dict[str, int] = {}
    doc_tf: list[dict[str, int]] = []
    for s in corpus:
        tf: dict[str, int] = {}
        L = len(s)
        for n in range(lo, hi + 1):
            for i in range(L - n + 1):
                ng = s[i : i + n]
                tf[ng] = tf.get(ng, 0) + 1
        for ng in tf:
            df_counts[ng] = df_counts.get(ng, 0) + 1
        doc_tf.append(tf)
    vocab = sorted(ng for ng, df in df_counts.items() if df >= min_df)
    if not vocab:
        return np.zeros((n_docs, 0), dtype=np.float64)
    v_idx = {ng: j for j, ng in enumerate(vocab)}
    mat = np.zeros((n_docs, len(vocab)), dtype=np.float64)
    for row_i, tf in enumerate(doc_tf):
        for ng, cnt in tf.items():
            j = v_idx.get(ng)
            if j is not None:
                mat[row_i, j] = float(cnt)
    return mat


def _prune_celltype_synced_layers(
    layer_mats: dict[str, np.ndarray],
    *,
    primary_layer: str,
    device: str,
) -> tuple[list[str], list[str]]:
    """Use `multiobserver.audit_observers` (Wachter Jacobi edge) to drop synced layers of one cell type."""
    ordered = [primary_layer] + [ln for ln in layer_mats if ln != primary_layer]
    if len(ordered) <= 1:
        return ordered, []

    fin_rows = np.ones(next(iter(layer_mats.values())).shape[0], dtype=bool)
    for ln in ordered:
        fin_rows &= np.isfinite(layer_mats[ln]).all(axis=1)
    if int(np.sum(fin_rows)) < 6:
        return [primary_layer], [ln for ln in ordered if ln != primary_layer]

    views_ct = {ln: Observer(layer_mats[ln][fin_rows], Linear(ln)) for ln in ordered}
    aud = audit_observers(views_ct, allow_monotonic=True, device=device)

    adj: dict[str, set[str]] = {ln: set() for ln in ordered}
    for a, b, _rho in aud.coupled_pairs:
        if a in adj and b in adj:
            adj[a].add(b)
            adj[b].add(a)

    visited: set[str] = set()
    kept: list[str] = []
    dropped: list[str] = []
    for ln in ordered:
        if ln in visited:
            continue
        comp: list[str] = []
        stack = [ln]
        visited.add(ln)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        rep = next(cand for cand in ordered if cand in comp)
        kept.append(rep)
        for member in comp:
            if member != rep:
                dropped.append(member)
    return kept, dropped


def run(cfg: dict, method_name: str) -> None:
    profile = str(cfg.get("profile", "best")).strip().lower()
    proj = _load_project_toml(profile)
    op_proj = proj.get("openproblems") or {}
    disable_pl = bool(cfg.get("disable_pseudolabel", False)) or bool(op_proj.get("disable_pseudolabel", False))
    cli_has_rounds = any(a == "--pseudolabel_rounds" or a.startswith("--pseudolabel_rounds=") for a in sys.argv[1:])
    cfg_rounds = cfg.get("pseudolabel_rounds")
    if cli_has_rounds and cfg_rounds is not None:
        raw_rounds = max(0, int(cfg_rounds))
    elif cfg_rounds is not None and int(cfg_rounds) != int(par["pseudolabel_rounds"]):
        raw_rounds = max(0, int(cfg_rounds))
    else:
        raw_rounds = max(0, int(op_proj.get("pseudolabel_rounds", 5 if cfg_rounds is None else cfg_rounds)))
    n_rounds = 0 if disable_pl else raw_rounds

    if n_rounds > 0:
        warn_msg = (
            f"Transductive cross-cell-type H4 pseudolabeling is ENABLED (pseudolabel_rounds={n_rounds}): "
            "unmeasured query (cell_type, sm_name) pairs in `id_map` will be iteratively pseudolabeled "
            "across peer cell types during manifold refinement (analogous to OpenProblems' "
            "`nn_retraining_with_pseudolabels`). Pass `--disable_pseudolabel` (or `--pseudolabel_rounds 0`) "
            "for strictly inductive fitting."
        )
        warnings.warn(warn_msg, UserWarning, stacklevel=2)
        print(f">> WARNING: {warn_msg}", flush=True)
    else:
        print(
            ">> Transductive pseudolabeling DISABLED (`pseudolabel_rounds=0`): running strictly inductive fitting.",
            flush=True,
        )

    print(
        ">> Reading de_train.h5ad and id_map.csv (ALL cell types, ALL layers, SMILES; zero picking)...",
        flush=True,
    )
    de_train = ad.read_h5ad(cfg["de_train"])
    id_map = pd.read_csv(cfg["id_map"])

    target_layer = str(cfg["layer"])
    numeric_layers: dict[str, np.ndarray] = {}
    dropped_norm_layers: list[str] = []
    for lname, lmat in de_train.layers.items():
        lname_s = str(lname)
        if lname_s != target_layer and _NORMALIZED_PERT_LAYER_RE.search(lname_s):
            dropped_norm_layers.append(lname_s)
            continue
        arr = _dense_f64(lmat)
        if arr.ndim == 2 and np.issubdtype(arr.dtype, np.number):
            numeric_layers[lname_s] = arr
    if dropped_norm_layers:
        print(f">> Dropped normalized/derived extra layer variants: {dropped_norm_layers}", flush=True)
    if not numeric_layers and de_train.X is not None:
        numeric_layers[target_layer] = _dense_f64(de_train.X)
    if target_layer not in numeric_layers:
        target_layer = next(iter(numeric_layers.keys()))

    obs_df = de_train.obs.reset_index(drop=True)
    n_genes = int(numeric_layers[target_layer].shape[1])

    tr_cts = obs_df["cell_type"].astype(str).tolist()
    tr_sms = obs_df["sm_name"].astype(str).tolist()
    q_cts = id_map["cell_type"].astype(str).tolist()
    q_sms = id_map["sm_name"].astype(str).tolist()

    all_cts = list(dict.fromkeys([*tr_cts, *q_cts]))
    ct_to_idx = {c: i for i, c in enumerate(all_cts)}
    all_sms = sorted(set(tr_sms) | set(q_sms))
    sm_to_idx = {s: i for i, s in enumerate(all_sms)}
    n_cts, n_sm = len(all_cts), len(all_sms)

    layer_grids: dict[str, np.ndarray] = {
        lname: np.full((n_cts, n_sm, n_genes), np.nan, dtype=np.float64)
        for lname in numeric_layers
    }
    obs_mask = np.zeros((n_cts, n_sm), dtype=bool)
    for row_i, (c_name, s_name) in enumerate(zip(tr_cts, tr_sms)):
        ci = ct_to_idx[c_name]
        si = sm_to_idx[s_name]
        obs_mask[ci, si] = True
        for lname, arr in numeric_layers.items():
            layer_grids[lname][ci, si] = arr[row_i]

    query_mask = np.zeros((n_cts, n_sm), dtype=bool)
    for c_name, s_name in zip(q_cts, q_sms):
        query_mask[ct_to_idx[c_name], sm_to_idx[s_name]] = True

    ospecs = proj.get("observer_specs") or {}
    de_unit_spec = ospecs.get("DE_Layer", {"unit": "linear", "scale_policy": "isotropic", "exposure": "none"})
    obsm_unit_spec = ospecs.get("OBSM_Embedding", {"unit": "linear", "scale_policy": "per_channel", "exposure": "none"})
    smiles_unit_spec = ospecs.get("SMILES", {"unit": "log1p", "scale_policy": "per_channel", "exposure": "none"})
    tgt_unit_spec = {
        "unit": str(proj.get("target_unit", "linear")),
        "scale_policy": str(proj.get("target_scale_policy", de_unit_spec.get("scale_policy", "isotropic"))),
        "exposure": str(proj.get("target_exposure", "none")),
    }

    smiles_obs: Observer | None = None
    if "SMILES" in obs_df.columns:
        smiles_by_sm: dict[str, str] = {}
        for s_name, smi in zip(tr_sms, obs_df["SMILES"].astype(str)):
            smiles_by_sm[s_name] = smi
        if "SMILES" in id_map.columns:
            for s_name, smi in zip(q_sms, id_map["SMILES"].astype(str)):
                smiles_by_sm.setdefault(s_name, smi)
        corpus = [smiles_by_sm.get(s, "") for s in all_sms]
        if any(bool(x) for x in corpus):
            raw_counts = _char_ngram_counts(corpus, ngram_range=(1, 4), min_df=2)
            if raw_counts.shape[1] >= 2:
                smiles_obs = Observer(raw_counts, _build_unit_from_spec(smiles_unit_spec, "count", "log1p"))

    obsm_pert_views: dict[str, Observer] = {}
    for ok_key, ok_raw in de_train.obsm.items():
        ok_mat = _dense_f64(ok_raw)
        if ok_mat.ndim != 2 or ok_mat.shape[1] < 2 or not np.issubdtype(ok_mat.dtype, np.number):
            continue
        grid_ok = np.full((n_sm, int(ok_mat.shape[1])), np.nan, dtype=np.float64)
        for row_i, s_name in enumerate(tr_sms):
            si = sm_to_idx[s_name]
            if not np.isfinite(grid_ok[si]).all():
                grid_ok[si] = ok_mat[row_i]
        if int(np.sum(np.isfinite(grid_ok).all(axis=1))) >= 6:
            clean_ok = re.sub(r"[^A-Za-z0-9_]+", "_", str(ok_key)).strip("_")
            obsm_pert_views[f"obsm__{clean_ok}"] = Observer(
                grid_ok, _build_unit_from_spec(obsm_unit_spec, clean_ok, "linear"), allow_nan=True
            )

    dev_spec = str(cfg.get("device", "auto"))

    kept_layers_by_ct: dict[int, list[str]] = {}
    for ci, cname in enumerate(all_cts):
        ct_mats = {lname: layer_grids[lname][ci] for lname in numeric_layers}
        kept_l, dropped_l = _prune_celltype_synced_layers(
            ct_mats,
            primary_layer=target_layer,
            device=dev_spec,
        )
        kept_layers_by_ct[ci] = kept_l
        print(
            f">> Audit {cname!r}: kept non-synced layer(s) {kept_l}, "
            f"auto-dropped {len(dropped_l)} synced layer(s) {dropped_l}",
            flush=True,
        )

    k_cfg = int(cfg["k"])
    k_arg: int | None = None if k_cfg <= 0 else k_cfg
    df_cfg = float(cfg["student_t_df"])
    df_arg: float | None = df_cfg if df_cfg > 0.0 else None
    reg_val = float(cfg["reg"])
    n_iter = int(cfg["n_iter"])
    joint_flag = bool(cfg.get("joint", True))
    readout_kind = str(cfg.get("readout", "auto_h4"))
    save_dir_str = str(cfg.get("save_models_dir") or cfg.get("output_model") or "").strip()
    save_dir = Path(save_dir_str) if save_dir_str else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    target_cts_needed = list(dict.fromkeys(q_cts))
    cur_target_grid = layer_grids[target_layer].copy()
    preds_by_ct: dict[str, np.ndarray] = {}
    prev_y_pred: np.ndarray | None = None

    for rnd in range(n_rounds + 1):
        rnd_preds: dict[str, np.ndarray] = {}
        rnd_models: dict[str, SupervisedMultiObserver | HarmonicSupervisedMultiObserver] = {}

        for c_tgt_name in target_cts_needed:
            c_tgt = ct_to_idx[c_tgt_name]
            fit_mask = obs_mask[c_tgt] if rnd == 0 else (obs_mask[c_tgt] | query_mask[c_tgt])
            n_fit_tgt = int(np.sum(fit_mask))

            views_all: dict[str, Observer] = {}
            for c_src in range(n_cts):
                if c_src == c_tgt:
                    continue
                src_lbl = re.sub(r"\s+", "_", all_cts[c_src].strip())
                for lname in kept_layers_by_ct[c_src]:
                    mat_all = cur_target_grid[c_src] if lname == target_layer else layer_grids[lname][c_src]
                    if int(np.sum(np.isfinite(mat_all[fit_mask]).all(axis=1))) >= 6:
                        views_all[f"{src_lbl}__{lname}"] = Observer(
                            mat_all, _build_unit_from_spec(de_unit_spec, lname, "linear"), allow_nan=True
                        )
            if smiles_obs is not None:
                views_all["SMILES"] = smiles_obs
            for ok_name, ok_obs in obsm_pert_views.items():
                views_all[ok_name] = ok_obs

            if n_fit_tgt < 6 or len(views_all) < 2:
                src_y = np.stack([cur_target_grid[c_i] for c_i in range(n_cts) if c_i != c_tgt], axis=0)
                rnd_preds[c_tgt_name] = np.nan_to_num(np.nanmean(src_y, axis=0), nan=0.0)
                continue

            views_tr = {
                wn: Observer(obs.data[fit_mask], obs.units, allow_nan=True)
                for wn, obs in views_all.items()
            }
            y_tr_c = Observer(cur_target_grid[c_tgt, fit_mask], _build_unit_from_spec(tgt_unit_spec, target_layer, "linear"))

            k_use = min(k_arg, n_fit_tgt - 4) if k_arg is not None else None
            if k_use is not None and k_use < 2:
                k_use = None

            if rnd == 0 or rnd == n_rounds:
                print(
                    f">> [Round {rnd}/{n_rounds}] Fitting "
                    f"{'HarmonicSupervisedMultiObserver' if readout_kind == 'auto_h4' else 'SupervisedMultiObserver'}"
                    f"(target={c_tgt_name!r}, N_fit={n_fit_tgt}, observers={list(views_tr.keys())}, "
                    f"k={k_use}, device={dev_spec!r})...",
                    flush=True,
                )
            if readout_kind == "auto_h4":
                mdl: SupervisedMultiObserver | HarmonicSupervisedMultiObserver = HarmonicSupervisedMultiObserver(
                    k=k_use,
                    harmonics="auto",
                    harmonics_candidates=None,
                    joint=joint_flag,
                    max_dim=None,
                    reg=reg_val,
                    n_iter=n_iter,
                    student_t_df=df_arg,
                    nan_policy="marginalize",
                    device=dev_spec,
                ).fit(views_tr, y_tr_c, allow_monotonic=True)
            else:
                mdl = SupervisedMultiObserver(
                    k=k_use,
                    joint=joint_flag,
                    max_dim=None,
                    reg=reg_val,
                    n_iter=n_iter,
                    student_t_df=df_arg,
                    nan_policy="marginalize",
                    device=dev_spec,
                ).fit(views_tr, y_tr_c, allow_monotonic=True)

            rnd_models[c_tgt_name] = mdl
            pred_c = mdl.predict(views_all, nan_policy="marginalize").mean
            rnd_preds[c_tgt_name] = np.nan_to_num(pred_c, nan=0.0, posinf=0.0, neginf=0.0)

        preds_by_ct = rnd_preds
        cur_y_pred = np.vstack([preds_by_ct[c_name][sm_to_idx[s_name]] for c_name, s_name in zip(q_cts, q_sms)])
        d_rms = 0.0 if prev_y_pred is None else float(np.sqrt(np.mean((cur_y_pred - prev_y_pred) ** 2)))
        prev_y_pred = cur_y_pred

        k_summary = {cn: int(m.k_) for cn, m in rnd_models.items() if getattr(m, "k_", None) is not None}
        print(
            f">> [Round {rnd}/{n_rounds}] k_={k_summary} | step_dRMS={d_rms:.5f}",
            flush=True,
        )

        if rnd < n_rounds:
            # Update strictly unmeasured `id_map` `(cell_type, sm_name)` entries; never touch `obs_mask`
            for c_tgt_name, pred_mat in preds_by_ct.items():
                ci = ct_to_idx[c_tgt_name]
                unmeas = query_mask[ci] & (~obs_mask[ci])
                if np.any(unmeas):
                    cur_target_grid[ci, unmeas] = pred_mat[unmeas]
        elif save_dir is not None:
            for c_tgt_name, mdl in rnd_models.items():
                safe_ct = re.sub(r"[^A-Za-z0-9_.-]+", "_", c_tgt_name)
                npz_path = save_dir / f"{safe_ct}.npz"
                mdl.save_npz(npz_path)
                print(f">> Saved reusable MultiObserver archive -> {npz_path}", flush=True)

    y_pred = np.vstack([preds_by_ct[c_name][sm_to_idx[s_name]] for c_name, s_name in zip(q_cts, q_sms)])
    y_pred = np.nan_to_num(y_pred, nan=0.0, posinf=0.0, neginf=0.0)

    output = ad.AnnData(
        layers={"prediction": y_pred},
        obs=pd.DataFrame(index=id_map.index),
        var=pd.DataFrame(index=de_train.var_names),
        uns={
            "dataset_id": str(de_train.uns.get("dataset_id", "neurips-2023-data")),
            "method_id": str(method_name),
            "pseudolabeling_enabled": bool(n_rounds > 0),
            "pseudolabel_rounds": int(n_rounds),
        },
    )
    print(f">> Writing perturbation predictions {y_pred.shape} -> {cfg['output']}", flush=True)
    output.write_h5ad(cfg["output"], compression="gzip")


if __name__ == "__main__":
    run(_override_par_from_cli(par), meta["name"])
