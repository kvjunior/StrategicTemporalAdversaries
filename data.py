"""
================================================================================
data.py - Dataset loading, synthesis, and federated partitioning
================================================================================

Single public entry point used by the rest of the codebase:

    build_data_pipeline(config, dataset_name) -> {"data": <graph>, "meta": {...}}

A dataset is returned as a dict with two keys:

    "data"  : a TemporalGraphData object (PyG-`Data`-compatible) exposing
              .x, .edge_index, .edge_attr, .timestamps, .y, .num_nodes,
              and an edge-indexed Dataset surface (__len__/__getitem__).
    "meta"  : node_dim, edge_dim, num_classes, time_window, reference_time,
              fraud_ratio, name, synthetic, plus diagnostics.

--------------------------------------------------------------------------------
CONTRACT WITH federated.py  (read this before changing either file)
--------------------------------------------------------------------------------
The graph is EDGE-INDEXED: ``len(graph) == graph.num_edges`` and ``graph[i]``
returns the i-th EDGE. Federated clients therefore partition over EDGES, not
nodes, and MUST build their DataLoaders through :func:`make_edge_dataloader`
(or the convenience :func:`make_client_loaders`), which install the required
``collate_fn``. A bare ``DataLoader(Subset(graph, idx))`` will NOT work because
the default collate cannot assemble the per-edge dicts into a mini-graph.

This is deliberate: a node-indexed split would silently train on the wrong
records (the classic node-vs-edge index bug). The single source of truth for
"how to turn a graph into client loaders" lives here, in
:func:`make_client_loaders`, so federated.py just calls it.

--------------------------------------------------------------------------------
TWO DATA SOURCES (selected automatically)
--------------------------------------------------------------------------------
  1. Real on-disk data. If the dataset's ``path`` contains ``graph.pt`` or the
     raw CSVs this loader understands, it is loaded. Feature dimensions are read
     FROM THE TENSORS (never assumed from config); the config is only used to
     cross-check (a mismatch is logged loudly).

  2. Synthetic fallback. If no on-disk data is found, a temporal fraud-graph is
     synthesised with the declared statistics (scaled down for tractability).
     Synthetic datasets set ``meta["synthetic"] = True`` and emit a warning so
     synthetic numbers can never be mistaken for real results.

--------------------------------------------------------------------------------
KEY CORRECTNESS NOTES
--------------------------------------------------------------------------------
* Timestamps are stored as float64 (torch.double). Blockchain timestamps are
  epoch seconds (~1.5e9); float32 has only ~7 significant digits, which would
  collapse any two timestamps closer than ~128 s to the same value and destroy
  the temporal-decay kernel K(d)=exp(-alpha d) that the whole method depends on.
* Determinism is via an explicit numpy Generator (PCG64); no global RNG state is
  touched, so results are reproducible and parallel-safe.

Author: Anonymous (triple-blind review)
================================================================================
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Torch supplies the tensor surface the models consume. Any code path that
# builds a dataset for training already needs torch; the pure-analysis
# protocols never call build_data_pipeline, so keeping this import optional lets
# `--analyze` run in a torch-free environment.
try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - torch present in any training env
    _HAS_TORCH = False


# ============================================================================
# Section 1.  The graph container (PyG-`Data`-compatible)
# ============================================================================

class TemporalGraphData:
    """A minimal, PyG-`Data`-compatible temporal graph.

    Attribute surface used across the codebase::

        x           : [N, node_dim]  float32   node features
        edge_index  : [2, E]         int64     directed edges (src -> dst)
        edge_attr   : [E, edge_dim]  float32   edge features
        timestamps  : [E]            float64   per-edge timestamps (seconds)
        y           : [N]            int64     node labels (0 honest, 1 fraud)
        num_nodes   : int

    Indexing is over EDGES (see the module-level CONTRACT). ``graph[i]`` returns
    a single-edge dict; batches are assembled by the collate produced in
    :func:`_make_collate` and wired up by :func:`make_edge_dataloader`.
    """

    def __init__(
        self,
        x: "torch.Tensor",
        edge_index: "torch.Tensor",
        edge_attr: "torch.Tensor",
        timestamps: "torch.Tensor",
        y: "torch.Tensor",
        num_nodes: Optional[int] = None,
        *,
        validate: bool = True,
    ) -> None:
        self.x = x
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.timestamps = timestamps
        self.y = y
        self._num_nodes = int(num_nodes if num_nodes is not None else x.size(0))
        if validate:
            self.validate()

    # -- integrity check (fail fast with a clear message) -------------------
    def validate(self) -> "TemporalGraphData":
        """Assert internal shape/dtype consistency. Raises ValueError on any
        violation. Catches the bugs that otherwise surface as cryptic CUDA
        shape errors three modules downstream.
        """
        if self.edge_index.dim() != 2 or self.edge_index.size(0) != 2:
            raise ValueError(
                f"edge_index must be [2, E]; got {tuple(self.edge_index.shape)}"
            )
        E = self.edge_index.size(1)
        N = self._num_nodes
        if self.x.dim() != 2 or self.x.size(0) != N:
            raise ValueError(
                f"x must be [num_nodes={N}, node_dim]; got {tuple(self.x.shape)}"
            )
        if self.y.dim() != 1 or self.y.size(0) != N:
            raise ValueError(
                f"y must be [num_nodes={N}]; got {tuple(self.y.shape)}"
            )
        if self.edge_attr.size(0) != E:
            raise ValueError(
                f"edge_attr must have E={E} rows; got {tuple(self.edge_attr.shape)}"
            )
        if self.timestamps.dim() != 1 or self.timestamps.size(0) != E:
            raise ValueError(
                f"timestamps must be [E={E}]; got {tuple(self.timestamps.shape)}"
            )
        if E > 0:
            max_idx = int(self.edge_index.max())
            if max_idx >= N:
                raise ValueError(
                    f"edge_index references node {max_idx} >= num_nodes={N}"
                )
        # Timestamps must be high-precision: epoch seconds need float64.
        if self.timestamps.dtype != torch.float64:
            logger.warning(
                "timestamps dtype is %s, not float64; epoch-second precision "
                "may be lost. Prefer torch.float64 for timestamps.",
                self.timestamps.dtype,
            )
        return self

    # -- PyG-compatible properties ------------------------------------------
    @property
    def num_nodes(self) -> int:
        return self._num_nodes

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.size(1))

    @property
    def node_dim(self) -> int:
        return int(self.x.size(1)) if self.x.dim() > 1 else 1

    @property
    def edge_dim(self) -> int:
        return int(self.edge_attr.size(1)) if self.edge_attr.dim() > 1 else 1

    # Back-compat alias (PyG name).
    @property
    def num_node_features(self) -> int:
        return self.node_dim

    # -- edge-indexed Dataset surface (for Subset/DataLoader) ---------------
    def __len__(self) -> int:
        return self.num_edges

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Return a single EDGE as a dict. Real batching happens in the
        collate produced by :func:`_make_collate`.
        """
        return {
            "edge_id": int(idx),
            "src": int(self.edge_index[0, idx]),
            "dst": int(self.edge_index[1, idx]),
            "edge_attr": self.edge_attr[idx],
            "timestamp": self.timestamps[idx],
        }

    # -- device / copy helpers (mimic PyG) ----------------------------------
    def to(self, device) -> "TemporalGraphData":
        self.x = self.x.to(device)
        self.edge_index = self.edge_index.to(device)
        self.edge_attr = self.edge_attr.to(device)
        self.timestamps = self.timestamps.to(device)
        self.y = self.y.to(device)
        return self

    def clone(self) -> "TemporalGraphData":
        return TemporalGraphData(
            self.x.clone(), self.edge_index.clone(), self.edge_attr.clone(),
            self.timestamps.clone(), self.y.clone(), self._num_nodes,
            validate=False,
        )

    def __repr__(self) -> str:
        return (
            f"TemporalGraphData(num_nodes={self.num_nodes}, "
            f"num_edges={self.num_edges}, node_dim={self.node_dim}, "
            f"edge_dim={self.edge_dim})"
        )


# ============================================================================
# Section 2.  Edge-batch collation + DataLoader factory
# ============================================================================

class _EdgeBatch:
    """A mini-graph assembled from a batch of edges.

    Carries the same attribute surface as TemporalGraphData so the model's
    forward pass and federated.py's batch loop (``batch.x``, ``batch.y``,
    ``batch.edge_index``, ``batch.edge_attr``, ``batch.timestamps``) work
    unchanged. Nodes are RE-INDEXED to the unique nodes touched by the batch's
    edges, so .x and .y are gathered for exactly those nodes.
    """

    __slots__ = ["x", "edge_index", "edge_attr", "timestamps", "y",
                 "n_id", "num_nodes", "graph"]

    def __init__(self, x, edge_index, edge_attr, timestamps, y, n_id):
        self.x = x
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.timestamps = timestamps
        self.y = y
        self.n_id = n_id                  # original (global) node ids
        self.num_nodes = int(x.size(0))
        self.graph = None                 # filled by the collate (see below)

    def to(self, device):
        self.x = self.x.to(device)
        self.edge_index = self.edge_index.to(device)
        self.edge_attr = self.edge_attr.to(device)
        self.timestamps = self.timestamps.to(device)
        self.y = self.y.to(device)
        if self.graph is not None:
            self.graph = self.graph.to(device)
        return self


def _make_collate(parent: TemporalGraphData):
    """Build a collate_fn closed over the parent graph (for node features)."""

    def collate_edges(edge_dicts: List[Dict[str, Any]]) -> _EdgeBatch:
        srcs = torch.tensor([e["src"] for e in edge_dicts], dtype=torch.long)
        dsts = torch.tensor([e["dst"] for e in edge_dicts], dtype=torch.long)
        ts = torch.stack([e["timestamp"] for e in edge_dicts]).to(torch.float64)
        ea = torch.stack([e["edge_attr"] for e in edge_dicts]).float()

        # Re-index the unique nodes touched by these edges. torch.unique with
        # return_inverse maps each of the 2E endpoints into the sorted-unique
        # node-id array; the first E entries are srcs, the next E are dsts.
        touched = torch.cat([srcs, dsts])
        n_id, inverse = torch.unique(touched, return_inverse=True)
        E = len(edge_dicts)
        local_edge_index = torch.stack([inverse[:E], inverse[E:]], dim=0)

        x = parent.x[n_id]
        y = parent.y[n_id]
        batch = _EdgeBatch(x, local_edge_index, ea, ts, y, n_id)
        # Attach a graph-shaped view so the adversary game (which reads
        # ``batch.graph``) has a structural handle.
        batch.graph = TemporalGraphData(
            x, local_edge_index, ea, ts, y,
            num_nodes=int(x.size(0)), validate=False,
        )
        return batch

    return collate_edges


def make_edge_dataloader(
    data: TemporalGraphData,
    indices: Optional[Sequence[int]],
    batch_size: int,
    shuffle: bool = False,
):
    """Create a DataLoader over a (subset of) the graph's EDGES that yields
    :class:`_EdgeBatch` mini-graphs, with the required collate installed.

    Also attaches ``.graph`` (a standalone subset graph, or the full graph)
    so the adversary game can read/replace the local graph.

    Returns ``None`` if there are no edges (mirrors federated.py's contract).
    """
    from torch.utils.data import DataLoader, Subset

    if indices is not None and len(indices) == 0:
        return None
    source = Subset(data, list(indices)) if indices is not None else data
    loader = DataLoader(
        source,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=_make_collate(data),
    )
    # Expose a structural graph handle for the adversary game hook.
    loader.graph = (                                   # type: ignore[attr-defined]
        _subset_graph(data, list(indices)) if indices is not None else data
    )
    return loader


def _subset_graph(data: TemporalGraphData, edge_indices: Sequence[int]) -> TemporalGraphData:
    """Build a standalone TemporalGraphData containing only the given EDGES,
    re-indexed to the touched nodes. Used as the adversary's ``local_graph``.
    """
    idx = torch.as_tensor(list(edge_indices), dtype=torch.long)
    ei = data.edge_index[:, idx]
    ea = data.edge_attr[idx]
    ts = data.timestamps[idx]
    touched, inverse = torch.unique(ei.reshape(-1), return_inverse=True)
    E = ei.size(1)
    local_ei = torch.stack([inverse[:E], inverse[E:]], dim=0)
    return TemporalGraphData(
        data.x[touched], local_ei, ea, ts, data.y[touched],
        num_nodes=int(touched.numel()), validate=False,
    )


# ============================================================================
# Section 3.  Federated partitioning (single source of truth)
# ============================================================================

def make_client_loaders(
    data: TemporalGraphData,
    num_clients: int,
    *,
    alpha: float = 0.5,
    min_edges_per_client: int = 100,
    batch_size: int = 256,
    train_frac: float = 0.8,
    rng: Optional[np.random.Generator] = None,
) -> List[Dict[str, Any]]:
    """Partition the graph's EDGES into ``num_clients`` non-IID client splits
    and return per-client {"train", "val"} edge DataLoaders.

    This is the single source of truth for federated partitioning. federated.py
    should call this rather than reimplementing splitting, which previously led
    to a node-vs-edge index mismatch and a missing collate_fn.

    Heterogeneity is induced with a Dirichlet(alpha) allocation over the label
    of each edge's *source* node (lower alpha => more skew). Within a client,
    edges are kept in temporal order (realistic for streaming transactions).

    Args:
        data: the full TemporalGraphData.
        num_clients: number of federated clients K.
        alpha: Dirichlet concentration (smaller => more non-IID).
        min_edges_per_client: borrow edges so no client is starved.
        batch_size: per-client local batch size.
        train_frac: fraction of each client's edges used for training.
        rng: numpy Generator for reproducibility; created if None.

    Returns:
        list of length K, each a dict {"train": DataLoader|None,
        "val": DataLoader|None}.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    E = data.num_edges
    if E == 0:
        return [{"train": None, "val": None} for _ in range(num_clients)]

    # Label each EDGE by its source node's label (fraud edges cluster on the
    # adversary side; this is what makes the split meaningfully non-IID).
    src = data.edge_index[0].cpu().numpy()
    edge_label = data.y.cpu().numpy()[src]
    classes = np.unique(edge_label)

    client_edges: List[List[int]] = [[] for _ in range(num_clients)]
    for c in classes:
        idx_c = np.where(edge_label == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet([alpha] * num_clients)
        counts = (proportions * len(idx_c)).astype(int)
        # Distribute rounding remainder.
        remainder = len(idx_c) - int(counts.sum())
        for i in range(abs(remainder)):
            counts[i % num_clients] += 1 if remainder > 0 else -1
        counts = np.clip(counts, 0, None)
        start = 0
        for i in range(num_clients):
            end = start + int(counts[i])
            client_edges[i].extend(idx_c[start:end].tolist())
            start = end

    # Borrow to satisfy the per-client minimum (never below the donor's floor).
    for i in range(num_clients):
        if len(client_edges[i]) < min_edges_per_client:
            largest = max(range(num_clients), key=lambda j: len(client_edges[j]))
            if largest == i:
                continue
            deficit = min_edges_per_client - len(client_edges[i])
            deficit = min(deficit, max(0, len(client_edges[largest]) - min_edges_per_client))
            if deficit <= 0:
                continue
            client_edges[i].extend(client_edges[largest][-deficit:])
            client_edges[largest] = client_edges[largest][:-deficit]

    # Temporal ordering within each client (index the EDGE timestamp array).
    ts = data.timestamps.cpu().numpy()
    loaders: List[Dict[str, Any]] = []
    for i in range(num_clients):
        edges_i = sorted(client_edges[i], key=lambda e: ts[e])
        n_train = int(train_frac * len(edges_i))
        train_idx, val_idx = edges_i[:n_train], edges_i[n_train:]
        loaders.append({
            "train": make_edge_dataloader(data, train_idx, batch_size, shuffle=False),
            "val": make_edge_dataloader(data, val_idx, batch_size, shuffle=False),
        })
    return loaders


# ============================================================================
# Section 4.  Synthetic temporal fraud-graph generator
# ============================================================================

@dataclass
class SynthesisSpec:
    """Parameters controlling synthetic graph generation."""
    num_nodes: int
    num_edges: int
    node_dim: int
    edge_dim: int
    fraud_ratio: float
    time_window: Tuple[float, float]
    # Fraud edges concentrate near the END of the window in tight bursts -
    # the structure the temporal-sensitivity attack exploits.
    fraud_temporal_concentration: float = 0.7   # in [0,1]; higher = burstier
    # Heavy-tail exponent for the preferential-attachment weights; smaller =>
    # heavier tail => a few large hubs (exchanges / mixers).
    degree_pareto_shape: float = 1.5
    homophily: float = 0.55                      # P(fraud src -> fraud dst)
    feature_separation: float = 0.9              # mean shift of fraud features
    rng_seed: int = 0

    def __post_init__(self) -> None:
        if not (0.0 < self.fraud_ratio < 1.0):
            raise ValueError(f"fraud_ratio must be in (0,1); got {self.fraud_ratio}")
        if self.num_nodes < 2:
            raise ValueError(f"num_nodes must be >= 2; got {self.num_nodes}")
        if self.num_edges < 1:
            raise ValueError(f"num_edges must be >= 1; got {self.num_edges}")
        if self.node_dim < 1 or self.edge_dim < 1:
            raise ValueError("node_dim and edge_dim must be >= 1")


def synthesize_temporal_fraud_graph(spec: SynthesisSpec) -> TemporalGraphData:
    """Generate a temporal transaction graph with realistic fraud structure.

    The generative model captures the three properties the paper's mechanisms
    depend on:

      1. Heavy-tailed degree - a few hub nodes accumulate many edges (exchanges
         / mixers), most nodes are low-degree. Implemented with Pareto-shaped
         preferential-attachment weights (NOT a uniform draw).
      2. Fraud homophily - fraud sources connect to other fraud nodes more
         often than chance (fraud rings), giving the GNN learnable signal.
      3. Temporal burstiness of fraud - fraud edges cluster near the reference
         time, which is exactly what the Strategic Temporal Adversary exploits
         and BoundedTNP defends against.

    Timestamps are float64 (epoch-second precision). Fully seeded (PCG64).
    """
    rng = np.random.default_rng(spec.rng_seed)
    N, E = spec.num_nodes, spec.num_edges
    t_lo, t_hi = spec.time_window
    span = max(t_hi - t_lo, 1e-9)

    # ----- node labels: fraud vs honest -----
    num_fraud = int(np.clip(round(N * spec.fraud_ratio), 1, N - 1))
    y = np.zeros(N, dtype=np.int64)
    fraud_nodes = rng.choice(N, size=num_fraud, replace=False)
    y[fraud_nodes] = 1
    is_fraud = y == 1

    # ----- node features (separable but noisy) -----
    x = rng.normal(0.0, 1.0, size=(N, spec.node_dim)).astype(np.float32)
    direction = rng.normal(0.0, 1.0, size=spec.node_dim).astype(np.float32)
    direction /= np.linalg.norm(direction) + 1e-8
    x[is_fraud] += spec.feature_separation * direction[None, :]

    # ----- preferential-attachment weights (true heavy tail) -----
    # Pareto(shape) has a genuine power-law tail; a few nodes get large weight.
    base_w = rng.pareto(spec.degree_pareto_shape, size=N) + 1.0
    base_w /= base_w.sum()

    src = rng.choice(N, size=E, p=base_w)
    dst = rng.choice(N, size=E, p=base_w)

    # Fraud homophily: redirect a fraction of fraud-sourced edges to fraud dsts.
    if num_fraud > 1:
        redirect = is_fraud[src] & (rng.random(E) < spec.homophily)
        n_redirect = int(redirect.sum())
        if n_redirect > 0:
            dst[redirect] = rng.choice(fraud_nodes, size=n_redirect, replace=True)

    # Remove self-loops.
    self_loop = src == dst
    dst[self_loop] = (dst[self_loop] + 1) % N

    # ----- timestamps: honest uniform; fraud bursty near t_hi (float64) -----
    ts = rng.uniform(t_lo, t_hi, size=E)                 # float64 by default
    conc = float(np.clip(spec.fraud_temporal_concentration, 0.0, 0.999))
    fraud_edge = is_fraud[src]
    n_fraud_edge = int(fraud_edge.sum())
    if n_fraud_edge > 0:
        a, b = 2.0 + 8.0 * conc, 2.0                     # Beta skewed toward 1
        u = rng.beta(a, b, size=n_fraud_edge)
        ts[fraud_edge] = t_lo + span * u

    # ----- edge features (first dim correlated with a heavy-tailed amount) ---
    edge_attr = rng.normal(0.0, 1.0, size=(E, spec.edge_dim)).astype(np.float32)
    if n_fraud_edge > 0:
        edge_attr[fraud_edge, 0] += rng.exponential(0.8, size=n_fraud_edge).astype(np.float32)

    # ----- assemble tensors -----
    if not _HAS_TORCH:                       # pragma: no cover
        raise RuntimeError("torch is required to build dataset tensors.")
    return TemporalGraphData(
        x=torch.from_numpy(x),
        edge_index=torch.from_numpy(np.stack([src, dst], axis=0)).long(),
        edge_attr=torch.from_numpy(edge_attr),
        timestamps=torch.from_numpy(ts),                 # float64 preserved
        y=torch.from_numpy(y),
        num_nodes=N,
    )


# ============================================================================
# Section 5.  Real on-disk loader
# ============================================================================

def _try_load_real(path: str) -> Optional[TemporalGraphData]:
    """Load a processed graph from disk if present, else return None.

    Recognised layouts (checked in order):
      1. ``<path>/graph.pt`` - a torch.save'd dict with keys
         x, edge_index, edge_attr, timestamps, y.
      2. ``<path>/{nodes.csv, edges.csv}`` - raw CSVs.
    """
    if not path or not os.path.isdir(path):
        return None

    pt_file = os.path.join(path, "graph.pt")
    if os.path.isfile(pt_file):
        logger.info("Loading processed graph from %s", pt_file)
        blob = _safe_torch_load(pt_file)
        return TemporalGraphData(
            x=blob["x"].float(),
            edge_index=blob["edge_index"].long(),
            edge_attr=blob["edge_attr"].float(),
            timestamps=blob["timestamps"].to(torch.float64),
            y=blob["y"].long(),
            num_nodes=int(blob.get("num_nodes", blob["x"].size(0))),
        )

    nodes_csv = os.path.join(path, "nodes.csv")
    edges_csv = os.path.join(path, "edges.csv")
    if os.path.isfile(nodes_csv) and os.path.isfile(edges_csv):
        logger.info("Assembling graph from CSVs in %s", path)
        return _load_from_csv(nodes_csv, edges_csv)

    return None


def _safe_torch_load(pt_file: str):
    """torch.load with weights_only=True when supported.

    PyTorch >= 2.6 defaults weights_only=True and will eventually refuse the
    permissive default; loading untrusted pickles can execute arbitrary code.
    We request the safe path and fall back only if the runtime is too old.
    """
    try:
        return torch.load(pt_file, map_location="cpu", weights_only=True)
    except TypeError:
        # Older torch without the weights_only kwarg.
        return torch.load(pt_file, map_location="cpu")


def _load_from_csv(nodes_csv: str, edges_csv: str) -> TemporalGraphData:
    """Assemble a graph from nodes.csv + edges.csv.

    Expected columns:
      nodes.csv: node_id, label, f0, f1, ...   (label: 0 honest / 1 fraud)
      edges.csv: src, dst, timestamp, e0, e1, ...
    """
    import csv

    node_ids: List[int] = []
    labels: List[int] = []
    node_feats: List[List[float]] = []
    with open(nodes_csv, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for row in reader:
            if not row:
                continue
            node_ids.append(int(row[0]))
            labels.append(int(row[1]))
            node_feats.append([float(v) for v in row[2:]])

    if not node_ids:
        raise ValueError(f"{nodes_csv} contains no data rows.")
    node_dim = len(node_feats[0])
    if any(len(feat) != node_dim for feat in node_feats):
        raise ValueError(
            f"{nodes_csv}: ragged feature rows (expected {node_dim} features each)."
        )

    id_map = {nid: i for i, nid in enumerate(sorted(set(node_ids)))}
    N = len(id_map)
    x = np.zeros((N, node_dim), dtype=np.float32)
    y = np.zeros(N, dtype=np.int64)
    for nid, lab, feat in zip(node_ids, labels, node_feats):
        i = id_map[nid]
        x[i] = feat
        y[i] = lab

    srcs: List[int] = []
    dsts: List[int] = []
    tss: List[float] = []
    efeats: List[List[float]] = []
    with open(edges_csv, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for row in reader:
            if not row:
                continue
            s, d = id_map.get(int(row[0])), id_map.get(int(row[1]))
            if s is None or d is None:
                continue
            srcs.append(s)
            dsts.append(d)
            tss.append(float(row[2]))
            efeats.append([float(v) for v in row[3:]])

    if not srcs:
        raise ValueError(f"{edges_csv} produced no usable edges.")
    edge_dim = len(efeats[0])
    if any(len(e) != edge_dim for e in efeats):
        raise ValueError(
            f"{edges_csv}: ragged edge-feature rows (expected {edge_dim} each)."
        )

    return TemporalGraphData(
        x=torch.from_numpy(x),
        edge_index=torch.tensor([srcs, dsts], dtype=torch.long),
        edge_attr=torch.tensor(efeats, dtype=torch.float32),
        timestamps=torch.tensor(tss, dtype=torch.float64),
        y=torch.from_numpy(y),
        num_nodes=N,
    )


# ============================================================================
# Section 6.  The public entry point
# ============================================================================

#: When synthesising we cap the declared (multi-million) node/edge counts to a
#: tractable size unless the config opts into full scale. Real data is never
#: scaled.
_DEFAULT_SYNTH_NODE_CAP = 5_000
_DEFAULT_SYNTH_EDGE_CAP = 40_000


def build_data_pipeline(config: Dict, dataset_name: str) -> Dict[str, Any]:
    """Build (or load) a dataset and return ``{"data": graph, "meta": {...}}``.

    Resolution order:
      1. Look up ``dataset_name`` in ``config["datasets"]``.
      2. Try to load real data from its ``path``.
      3. If absent, synthesize a scaled, seeded fraud-graph; meta["synthetic"]
         is set True.

    Feature dimensions in ``meta`` are ALWAYS taken from the actual graph (never
    assumed from config); a config mismatch is logged.
    """
    if not _HAS_TORCH:                       # pragma: no cover
        raise RuntimeError(
            "torch is required to build datasets. Install PyTorch, or use the "
            "analysis-only protocols (e.g. --analyze) which do not load data."
        )

    datasets_cfg = config.get("datasets", {})
    if dataset_name not in datasets_cfg:
        raise KeyError(
            f"Dataset {dataset_name!r} not found in config['datasets']. "
            f"Available: {sorted(datasets_cfg.keys())}"
        )
    ds_cfg = datasets_cfg[dataset_name]

    cfg_node_dim = int(ds_cfg.get("node_features_dim", 16))
    cfg_edge_dim = int(ds_cfg.get("edge_features_dim", 8))
    fraud_ratio = float(ds_cfg.get("fraud_ratio", 0.02))
    time_window = _resolve_time_window(ds_cfg.get("temporal_range"))

    # ---- try real data ----
    path = ds_cfg.get("path", "")
    graph = _try_load_real(path)
    synthetic = graph is None

    # ---- synthesize fallback ----
    if synthetic:
        synth_cfg = config.get("preprocessing", {}).get("synthesis", {})
        node_cap = int(synth_cfg.get("max_nodes", _DEFAULT_SYNTH_NODE_CAP))
        edge_cap = int(synth_cfg.get("max_edges", _DEFAULT_SYNTH_EDGE_CAP))
        N = min(int(ds_cfg.get("num_nodes", node_cap)), node_cap)
        E = min(int(ds_cfg.get("num_edges", edge_cap)), edge_cap)
        seed = int(config.get("privacy", {}).get("rng_seed", 0))
        logger.warning(
            "No on-disk data for %r at %r; SYNTHESISING a scaled graph "
            "(N=%s, E=%s). meta['synthetic']=True - do NOT report these as "
            "real experimental numbers.",
            dataset_name, path, f"{N:,}", f"{E:,}",
        )
        graph = synthesize_temporal_fraud_graph(SynthesisSpec(
            num_nodes=N, num_edges=E, node_dim=cfg_node_dim, edge_dim=cfg_edge_dim,
            fraud_ratio=fraud_ratio, time_window=time_window, rng_seed=seed,
        ))

    # Feature dims come from the ACTUAL graph; cross-check the config.
    node_dim, edge_dim = graph.node_dim, graph.edge_dim
    if not synthetic and (node_dim != cfg_node_dim or edge_dim != cfg_edge_dim):
        logger.warning(
            "Config declares node_dim=%d, edge_dim=%d but loaded graph has "
            "node_dim=%d, edge_dim=%d. Using the graph's dimensions.",
            cfg_node_dim, cfg_edge_dim, node_dim, edge_dim,
        )

    # num_classes and reference time from the data.
    num_classes = int(graph.y.max().item()) + 1 if graph.num_nodes else 2
    reference_time = _resolve_reference_time(graph, config, time_window)

    meta: Dict[str, Any] = {
        "name": ds_cfg.get("name", dataset_name),
        "dataset_key": dataset_name,
        "node_dim": node_dim,
        "edge_dim": edge_dim,
        "num_classes": max(num_classes, 2),
        "num_nodes": graph.num_nodes,
        "num_edges": graph.num_edges,
        "fraud_ratio": fraud_ratio,
        "time_window": time_window,
        "reference_time": reference_time,
        "synthetic": synthetic,
        "source_path": path,
    }
    logger.info("Dataset %r ready: %s (%s)", dataset_name, graph,
                "SYNTHETIC" if synthetic else "real")
    return {"data": graph, "meta": meta}


def _resolve_reference_time(
    graph: TemporalGraphData, config: Dict, time_window: Tuple[float, float],
) -> float:
    """The reference time t* the adversary targets.

    Defaults to a high quantile of the edge timestamps (robust to a single late
    outlier) rather than the raw max; configurable via
    ``config['preprocessing']['reference_time_quantile']`` in [0,1].
    """
    if graph.num_edges == 0:
        return float(time_window[1])
    q = float(config.get("preprocessing", {}).get("reference_time_quantile", 1.0))
    q = float(np.clip(q, 0.0, 1.0))
    ts = graph.timestamps.detach().cpu().numpy()
    return float(np.quantile(ts, q))


def _resolve_time_window(temporal_range: Any) -> Tuple[float, float]:
    """Convert a declared temporal range to a (lo, hi) float window in seconds.

    Accepts ["YYYY-MM-DD","YYYY-MM-DD"] (UTC epoch seconds), [num, num]
    (used as-is), or None -> (0.0, 1.0).
    """
    if not temporal_range or len(temporal_range) != 2:
        return (0.0, 1.0)
    lo, hi = temporal_range
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
        return (float(lo), float(hi))
    try:
        lo_t = datetime.strptime(str(lo), "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
        hi_t = datetime.strptime(str(hi), "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
        if hi_t <= lo_t:
            raise ValueError("non-increasing date range")
        return (float(lo_t), float(hi_t))
    except (ValueError, OSError):
        logger.warning("Could not parse temporal_range %r; using (0,1).", temporal_range)
        return (0.0, 1.0)


# Backwards-compatibility alias: some call sites import build_dataset directly.
def build_dataset(config: Dict, dataset_name: str) -> Dict[str, Any]:
    """Alias for :func:`build_data_pipeline` (kept for API compatibility)."""
    return build_data_pipeline(config, dataset_name)


# ============================================================================
# Section 7.  Self-test
# ============================================================================

if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    print("=" * 72)
    print("data.py self-test")
    print("=" * 72)

    cfg = {
        "datasets": {
            "ethereum_s": {
                "name": "Ethereum-S",
                "path": "data/ethereum_s",          # absent -> synthesize
                "num_nodes": 1_300_000,
                "num_edges": 6_800_000,
                "fraud_ratio": 0.021,
                "temporal_range": ["2020-01-01", "2020-06-30"],
                "edge_features_dim": 8,
                "node_features_dim": 16,
            }
        },
        "preprocessing": {"synthesis": {"max_nodes": 2000, "max_edges": 12000},
                          "reference_time_quantile": 0.999},
        "privacy": {"rng_seed": 0},
    }

    bundle = build_data_pipeline(cfg, "ethereum_s")
    data, meta = bundle["data"], bundle["meta"]
    print(f"\nGraph: {data}")
    print(f"Meta : node_dim={meta['node_dim']} edge_dim={meta['edge_dim']} "
          f"num_classes={meta['num_classes']} synthetic={meta['synthetic']}")
    print(f"Fraud: {int(data.y.sum())}/{data.num_nodes} "
          f"({100 * float(data.y.float().mean()):.2f}%)")
    print(f"Time : window={meta['time_window']}  t*={meta['reference_time']:.1f}")

    # Timestamp precision must survive (the float32 collapse bug).
    assert data.timestamps.dtype == torch.float64, "timestamps must be float64"
    n_unique = int(torch.unique(data.timestamps).numel())
    print(f"\nTimestamp dtype={data.timestamps.dtype}, distinct={n_unique}/{data.num_edges}")
    assert n_unique > 0.9 * data.num_edges, "timestamps collapsed - precision lost!"

    # Determinism.
    data2 = build_data_pipeline(cfg, "ethereum_s")["data"]
    assert bool(torch.equal(data.edge_index, data2.edge_index))
    print("Determinism: same seed -> identical graph  OK")

    # Heavy-tailed degree: there must be real hubs now.
    deg = torch.bincount(data.edge_index[0], minlength=data.num_nodes).float()
    ratio = float(deg.max() / (deg.mean() + 1e-9))
    print(f"Degree max/mean ratio = {ratio:.1f} (hubs present if >> 1)")
    assert ratio > 10.0, "no hubs - heavy-tail synthesis failed"

    # Validation catches a deliberately broken graph.
    try:
        TemporalGraphData(
            x=torch.zeros(3, 4), edge_index=torch.tensor([[0, 1], [1, 9]]),
            edge_attr=torch.zeros(2, 2), timestamps=torch.zeros(2, dtype=torch.float64),
            y=torch.zeros(3, dtype=torch.long),
        )
        raise SystemExit("validation FAILED to catch out-of-range edge")
    except ValueError:
        print("Validation: out-of-range edge_index rejected  OK")

    # Edge DataLoader round-trip.
    loader = make_edge_dataloader(data, list(range(min(1000, data.num_edges))),
                                  batch_size=128, shuffle=False)
    batch = next(iter(loader))
    print(f"\nBatch: x={tuple(batch.x.shape)} edge_index={tuple(batch.edge_index.shape)} "
          f"edge_attr={tuple(batch.edge_attr.shape)} y={tuple(batch.y.shape)} "
          f"ts={tuple(batch.timestamps.shape)} ts_dtype={batch.timestamps.dtype}")
    assert batch.x.size(0) == batch.y.size(0)
    assert batch.edge_index.size(0) == 2
    assert batch.timestamps.dtype == torch.float64
    assert batch.graph is not None and loader.graph is not None

    # Federated partitioning (the single source of truth).
    clients = make_client_loaders(data, num_clients=5, alpha=0.5,
                                   min_edges_per_client=50, batch_size=64,
                                   rng=np.random.default_rng(0))
    total = sum(len(c["train"].dataset) + len(c["val"].dataset)
                for c in clients if c["train"] and c["val"])
    print(f"\nFederated: {len(clients)} clients, "
          f"{total} edges allocated of {data.num_edges}")
    cb = next(iter(clients[0]["train"]))
    assert cb.edge_index.size(0) == 2 and cb.x.size(0) == cb.y.size(0)
    print("Client loader yields valid mini-graphs  OK")

    # Fraud temporal concentration (the attack surface).
    sif = data.y[data.edge_index[0]] == 1
    if int(sif.sum()) > 0:
        ft = data.timestamps[sif].mean().item()
        ht = data.timestamps[~sif].mean().item()
        print(f"\nMean ts - fraud={ft:.1f} honest={ht:.1f} -> fraud "
              f"{'LATER' if ft > ht else 'earlier'} (attack surface present)")
        assert ft > ht

    print("\n" + "=" * 72)
    print("All data.py self-tests passed.")
    print("=" * 72)
