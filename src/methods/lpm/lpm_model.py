"""Large Perturbation Model (LPM), a plain-PyTorch port of the authors' implementation.

Source: Miladinovic et al., "In-silico biological discovery with large perturbation models", Nature Computational
Science (2025), doi:10.1038/s43588-025-00870-1; code https://github.com/perturblib/perturblib at commit
9e79ae328ab532aa9de76a3586be93554d72fb4f (Apache-2.0, Copyright 2025 GlaxoSmithKline plc), file
perturb_lib/models/collection/lpm.py. Ported here without the PyTorch Lightning, polars and PlibData machinery:

* one learned embedding per symbol of the three dimensions: context (here the cell type), perturbation (the
  compound) and readout (the gene); vocabularies are the sorted symbols of the training data (perturb_lib
  data/access.py Vocabulary). Embeddings keep PyTorch's default N(0, 1) initialisation, as in the original, where
  `_init_weights` is applied to the predictor only;
* the predictor sees the concatenation [context, perturbation, readout] (lpm.py `forward`) and is `num_layers`
  blocks of Linear -> ReLU -> Dropout followed by Linear(hidden, 1) (lpm.py `build_predictor`); Linear weights use
  Xavier-uniform initialisation with the ReLU gain, biases PyTorch's default;
* training minimises the MSE of each (context, perturbation, readout) tuple over i.i.d. shuffled mini-batches of
  tuples (RandomSampler + BatchSampler, drop_last=False), with AdamW (PyTorch defaults besides the learning rate,
  so weight decay 0.01) and ExponentialLR stepped once per epoch (lpm.py `configure_optimizers`).

The original uses an EmbeddingBag with mean aggregation for the perturbation so that a combination "A+B" is the
mean of its parts; every perturbation in this benchmark is a single compound, for which the mean of one embedding is
that embedding, so a plain Embedding is used (identical function and initialisation). Unlike the original, which
silently maps an unseen perturbation to its "Control" symbol, an unknown symbol is an error here: LPM cannot
extrapolate to symbols outside its training vocabulary.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class LPMConfig:
    embedding_dim: int = 32
    hidden_dim: int = 512
    num_layers: int = 2
    dropout: float = 0.0
    learning_rate: float = 0.002
    learning_rate_decay: float = 0.99
    batch_size: int = 5000
    max_epochs: int = 50


class LPM(nn.Module):
    def __init__(self, n_context: int, n_perturbation: int, n_readout: int, cfg: LPMConfig):
        super().__init__()
        e = cfg.embedding_dim
        self.context_embedding = nn.Embedding(n_context, e)
        self.perturbation_embedding = nn.Embedding(n_perturbation, e)
        self.readout_embedding = nn.Embedding(n_readout, e)
        layers: list[nn.Module] = []
        for i in range(cfg.num_layers):
            layers += [nn.Linear(cfg.hidden_dim if i > 0 else 3 * e, cfg.hidden_dim), nn.ReLU(),
                       nn.Dropout(cfg.dropout)]
        layers.append(nn.Linear(cfg.hidden_dim if cfg.num_layers > 0 else 3 * e, 1))
        self.predictor = nn.Sequential(*layers)
        for module in self.predictor:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=nn.init.calculate_gain('relu'))

    def forward(self, context: torch.Tensor, perturbation: torch.Tensor, readout: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.context_embedding(context), self.perturbation_embedding(perturbation),
                       self.readout_embedding(readout)], dim=1)
        return self.predictor(z).squeeze(-1)


class Vocabulary:
    """Sorted symbols per dimension; lookups of unknown symbols raise KeyError."""

    def __init__(self, contexts, perturbations, readouts):
        self.contexts = sorted(set(map(str, contexts)))
        self.perturbations = sorted(set(map(str, perturbations)))
        self.readouts = list(map(str, readouts))          # gene order of the training matrix
        self._c = {s: i for i, s in enumerate(self.contexts)}
        self._p = {s: i for i, s in enumerate(self.perturbations)}

    def encode(self, contexts, perturbations) -> tuple[np.ndarray, np.ndarray]:
        missing = sorted({str(c) for c in contexts} - set(self._c)) + sorted(
            {str(p) for p in perturbations} - set(self._p))
        if missing:
            raise KeyError(f'symbols outside the training vocabulary (LPM cannot extrapolate): {missing[:5]}')
        return (np.array([self._c[str(c)] for c in contexts], dtype=np.int64),
                np.array([self._p[str(p)] for p in perturbations], dtype=np.int64))

    def to_dict(self) -> dict:
        return {'contexts': self.contexts, 'perturbations': self.perturbations, 'readouts': self.readouts}


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_lpm(values: np.ndarray, context_idx: np.ndarray, perturbation_idx: np.ndarray, n_context: int,
              n_perturbation: int, cfg: LPMConfig, seed: int, device: torch.device, *, epochs: int | None = None,
              validate=None, patience: int = 0, log=print) -> tuple[LPM, list[dict]]:
    """Train one LPM on every (row, gene) entry of `values` (rows x genes, float32).

    Row r has context context_idx[r] and perturbation perturbation_idx[r]; gene g is readout g. One epoch is one
    pass over all tuples in a random order. `validate(model) -> dict` (with key 'rmse') is called after each epoch
    when given; with patience > 0 training stops after `patience` epochs without improvement of its RMSE and the
    best epoch's weights are restored (the paper's early stopping; the released configurations train a fixed
    number of epochs, which is patience 0).
    """
    seed_everything(seed)
    n_rows, n_genes = values.shape
    model = LPM(n_context, n_perturbation, n_genes, cfg).to(device)
    y = torch.as_tensor(values, dtype=torch.float32, device=device).reshape(-1)
    ctx = torch.as_tensor(context_idx, device=device)
    pert = torch.as_tensor(perturbation_idx, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=cfg.learning_rate_decay)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    n = y.numel()
    history, best, best_state, stale = [], math.inf, None, 0
    for epoch in range(epochs if epochs is not None else cfg.max_epochs):
        started = time.monotonic()
        model.train()
        order = torch.randperm(n, device=device, generator=generator)
        total = torch.zeros((), device=device)
        for start in range(0, n, cfg.batch_size):
            flat = order[start:start + cfg.batch_size]
            rows, genes = flat // n_genes, flat % n_genes
            pred = model(ctx[rows], pert[rows], genes)
            loss = torch.mean((pred - y[flat]) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * flat.numel()
        scheduler.step()
        entry = {'epoch': epoch + 1, 'train_mse': float(total) / n, 'lr': scheduler.get_last_lr()[0],
                 'seconds': round(time.monotonic() - started, 2)}
        if validate is not None:
            entry.update(validate(model))
            if entry['rmse'] < best:
                best, stale = entry['rmse'], 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
        history.append(entry)
        log(entry)
        if patience and stale >= patience:
            break
    if patience and best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_lpm(model: LPM, context_idx: np.ndarray, perturbation_idx: np.ndarray, n_genes: int,
                device: torch.device) -> np.ndarray:
    """Predictions for every gene of each (context, perturbation) row: rows x genes, float32."""
    model.eval()
    genes = torch.arange(n_genes, device=device)
    out = np.empty((len(context_idx), n_genes), dtype=np.float32)
    for i, (c, p) in enumerate(zip(context_idx, perturbation_idx)):
        cc = torch.full((n_genes,), int(c), device=device, dtype=torch.long)
        pp = torch.full((n_genes,), int(p), device=device, dtype=torch.long)
        out[i] = model(cc, pp, genes).float().cpu().numpy()
    return out


def config_dict(cfg: LPMConfig) -> dict:
    return asdict(cfg)
