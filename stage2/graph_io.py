"""Graph inputs shared by the pCR and survival models."""

from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import InMemoryDataset


def cell_table(root, sample):
    folder = Path(root) / sample
    table = folder / "nuclei" / "all_nuclei_features_full_slide_sliding_window_robust_scaled.csv"
    if table.is_file():
        return table
    matches = list(folder.glob(f"full_slide_nuclei_features_*/{table.name}"))
    return matches[0] if len(matches) == 1 else table


def gene_positions(frame):
    """Read X_Y in level-1 pixels without changing the gene column order."""
    xy = frame.iloc[:, 0].str.split("_", expand=True).to_numpy(dtype=float)
    if xy.shape[1] != 2 or not np.isfinite(xy).all() or (xy < 0).any():
        raise ValueError("Expected finite, nonnegative X_Y coordinates in the first column")
    return xy


def load_graphs(dataset):
    """Support both graph lists and PyG's collated storage, including single slides."""
    content = torch.load(dataset.processed_paths[0], map_location="cpu")
    if isinstance(content, list):
        if not content:
            raise ValueError("Empty graph cache")
        dataset.data, dataset.slices = dataset.collate(content)
        return content
    dataset.data, dataset.slices = content
    return [InMemoryDataset.get(dataset, i) for i in range(dataset.len())]


def check_connections(graph):
    for key in (("cell", "c_g", "gene"), ("gene", "g_c", "cell")):
        if key not in graph.edge_types or graph[key].edge_index.numel() == 0:
            raise ValueError(
                f"Missing {key[1]} edges. Check the slide scale and patch coordinates, "
                "then rebuild the graph in an empty directory."
            )
