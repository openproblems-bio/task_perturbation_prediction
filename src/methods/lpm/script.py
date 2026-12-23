import json
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
import torch

## VIASH START
par = {
    "de_train": "resources/datasets/neurips-2023-data/de_train.h5ad",
    "id_map": "resources/datasets/neurips-2023-data/id_map.csv",
    "layer": "clipped_sign_log10_pval",
    "output": "output.h5ad",
    "output_model": None,
    "embedding_dim": 128,
    "hidden_dim": 256,
    "num_layers": 2,
    "dropout": 0.1,
    "learning_rate": 0.002,
    "learning_rate_decay": 0.97,
    "batch_size": 1000,
    "epochs": 21,
    "seeds": [13, 14, 15, 16, 17],
}
meta = {"name": "lpm", "resources_dir": "src/methods/lpm"}
## VIASH END

sys.path.append(meta["resources_dir"])
from lpm_model import LPMConfig, Vocabulary, predict_lpm, train_lpm  # noqa: E402

# The paper's runs use Lightning's deterministic mode; cuBLAS needs this setting for it.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True, warn_only=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f">> device: {device}", flush=True)

print(">> Load data", flush=True)
de_train = ad.read_h5ad(par["de_train"])
id_map = pd.read_csv(par["id_map"])
values = np.asarray(de_train.layers[par["layer"]], dtype=np.float32)
genes = list(de_train.var_names)
obs = de_train.obs

# Every (cell type, compound, gene) entry of the training matrix is one (context, perturbation, readout) tuple.
vocab = Vocabulary(obs["cell_type"], obs["sm_name"], genes)
train_ctx, train_pert = vocab.encode(obs["cell_type"], obs["sm_name"])
test_ctx, test_pert = vocab.encode(id_map["cell_type"], id_map["sm_name"])
print(f">> {len(vocab.contexts)} contexts, {len(vocab.perturbations)} perturbations, {len(genes)} readouts; "
      f"{values.size} training tuples; {len(id_map)} rows to predict", flush=True)

cfg = LPMConfig(embedding_dim=par["embedding_dim"], hidden_dim=par["hidden_dim"], num_layers=par["num_layers"],
                dropout=par["dropout"], learning_rate=par["learning_rate"],
                learning_rate_decay=par["learning_rate_decay"], batch_size=par["batch_size"],
                max_epochs=par["epochs"])
seeds = [int(s) for s in par["seeds"]]
prediction = np.zeros((len(id_map), len(genes)), dtype=np.float64)
models = []
for seed in seeds:
    print(f">> Train LPM, seed {seed}: {cfg}", flush=True)
    model, history = train_lpm(values, train_ctx, train_pert, len(vocab.contexts), len(vocab.perturbations), cfg,
                               seed, device, log=lambda e: print(f"   {e}", flush=True))
    prediction += predict_lpm(model, test_ctx, test_pert, len(genes), device)
    models.append(model)
# Average of the per-seed models (the authors average seeds in perturb_gym/evaluation.py).
prediction /= len(seeds)

if not np.isfinite(prediction).all():
    raise RuntimeError("non-finite predictions")

print(">> Write predictions", flush=True)
output = ad.AnnData(
    layers={"prediction": prediction},
    obs=pd.DataFrame(index=id_map["id"].astype(str)),
    var=pd.DataFrame(index=genes),
    uns={"dataset_id": de_train.uns["dataset_id"], "method_id": meta["name"]},
)
output.write_h5ad(par["output"], compression="gzip")

if par.get("output_model"):
    os.makedirs(par["output_model"], exist_ok=True)
    with open(os.path.join(par["output_model"], "lpm.json"), "w") as f:
        json.dump({"config": vars(cfg), "seeds": seeds, "layer": par["layer"], "vocabulary": vocab.to_dict()}, f)
    for seed, model in zip(seeds, models):
        torch.save(model.state_dict(), os.path.join(par["output_model"], f"lpm_seed{seed}.pt"))
