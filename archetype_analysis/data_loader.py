"""Data loading helpers for MHGL-ST stage3 analysis."""

from __future__ import annotations

import gc
import logging
import os
import types
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from MHGL_ST_model import HierarchicalMultiModalGNN
from stage2.stage2_pCR_training import ProcessedImageDataset

from .cohort_config import CohortSpec, canon_id, load_labels_for_cohort

__all__ = [
    "initialize_model",
    "load_all_cohorts",
    "build_sample_dict",
    "get_sample",
    "extract_all_data_for_analysis",
]


def initialize_model(
    cell_in_channels: int,
    gene_in_channels: int,
    hidden_channels: int,
    embedding_dim: int,
    out_channels: int,
    num_shared_clusters: int,
    gnn_type: str,
    num_attention_heads: int,
    dropout_rate: float,
    num_intra_modal_layers: int,
    num_inter_modal_layers: int,
) -> HierarchicalMultiModalGNN:
    model = HierarchicalMultiModalGNN(
        cell_in_channels,
        gene_in_channels,
        hidden_channels,
        embedding_dim,
        out_channels,
        num_shared_clusters,
        gnn_type,
        num_attention_heads,
        dropout_rate,
        num_intra_modal_layers,
        num_inter_modal_layers,
    )
    return model


def load_all_cohorts(
    cohort_specs: Optional[List[CohortSpec]] = None,
    allowlist: Optional[Iterable[str]] = None,
) -> Tuple[
    DataLoader,
    Dict[str, Tuple[ProcessedImageDataset, int]],
    Dict[str, str],
    Dict[str, str],
    Dict[str, int],
]:
    """Load ProcessedImageDatasets for all configured cohorts."""

    print("\n[SETUP] Loading datasets...")
    cohort_specs = cohort_specs or []

    patient_to_label: Dict[str, int] = {}
    patient_to_cohort: Dict[str, str] = {}
    datasets: Dict[str, ProcessedImageDataset] = {}
    cohort_pos_level: Dict[str, int] = {}
    cohort_svs: Dict[str, str] = {}
    cohort_geojson: Dict[str, str] = {}

    specs_to_use = (
        [spec for spec in cohort_specs if (not allowlist) or spec.name in allowlist]
        if cohort_specs
        else []
    )

    if not specs_to_use:
        raise ValueError("Select at least one cohort in the pCR configuration.")

    for spec in specs_to_use:
        try:
            label_map = load_labels_for_cohort(spec)
            for pid, val in label_map.items():
                patient_to_label[pid] = val
                patient_to_cohort[pid] = spec.name
        except Exception as exc:  # pragma: no cover
            logging.warning("Label parsing failed for cohort %s: %s", spec.name, exc)
        try:
            ds = ProcessedImageDataset(
                root=str(Path(spec.processed_root).expanduser()),
                nucle_root=str(Path(spec.cell_root).expanduser()),
                gene_root=str(Path(spec.gene_root).expanduser()),
                label_root=str(Path(spec.label.file).expanduser()) if spec.label else None,
                svs_root=str(Path(spec.svs_root).expanduser()) if spec.svs_root else None,
                original_patch_size_level0=spec.pos_level or 512,
            )
            datasets[spec.name] = ds
        except Exception as exc:  # pragma: no cover
            logging.warning("Dataset init failed for cohort %s: %s", spec.name, exc)
        if spec.svs_root:
            cohort_svs[spec.name] = str(Path(spec.svs_root).expanduser())
        if spec.geojson_root:
            cohort_geojson[spec.name] = str(Path(spec.geojson_root).expanduser())
        if spec.pos_level is not None:
            cohort_pos_level[spec.name] = spec.pos_level

    def _safe_sample_name(data):
        try:
            sn = data.misc_info.get("sample_name", None)
        except Exception:
            sn = None
        if sn is None:
            sn = getattr(data, "patient_id", None)
        if sn is None and hasattr(data, "__getitem__"):
            try:
                sn = data["name"]
            except Exception:
                sn = None
        return str(sn).strip() if sn is not None else ""

    def patched_get_factory(og_get, cohort_name):
        def patched_get(self, idx):
            data = og_get(idx)
            sample_name = _safe_sample_name(data)
            if cohort_name == "Purdue":
                raw = sample_name.split("_")[0] if "_" in sample_name else sample_name
                p_id = canon_id(raw)
                if p_id not in patient_to_label:
                    alt = p_id.zfill(3)
                    if alt in patient_to_label:
                        p_id = alt
            else:
                p_id = sample_name
            data.y = torch.tensor([patient_to_label.get(p_id, -1)], dtype=torch.long)
            data.patient_id = p_id
            data.cohort = patient_to_cohort.get(p_id, cohort_name)
            return data

        return patched_get

    class _OnDemandDataset(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            ds, idx = self.items[i]
            return ds.get(idx)

    items: List[Tuple[ProcessedImageDataset, int]] = []
    sample_index: Dict[str, Tuple[ProcessedImageDataset, int]] = {}
    for name, ds in datasets.items():
        if allowlist and name not in allowlist:
            continue
        try:
            ds.get = types.MethodType(patched_get_factory(ds.get, name), ds)
            for i in range(len(ds)):
                g = None
                try:
                    g = ds.get(i)
                    if int(getattr(g, "y", torch.tensor([-1]))[0].item()) != -1:
                        sid = str(getattr(g, "patient_id", "")).strip()
                        if sid:
                            items.append((ds, i))
                            sample_index[sid] = (ds, i)
                except Exception as exc:  # pragma: no cover
                    print(f"[WARN] skip {name} idx={i}: {exc}")
                finally:
                    del g
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            gc.collect()
        except Exception as exc:  # pragma: no cover
            print(f"[WARN] patch/get failed for {name}: {exc}")

    if not items:
        raise RuntimeError("No labeled samples were found. Please check dataset paths/labels.")

    loader = DataLoader(
        _OnDemandDataset(items),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda batch: batch[0],
    )
    print(f"  Total labeled samples: {len(loader.dataset)}")

    cohort_counts = {}
    for sid, (ds, idx) in sample_index.items():
        try:
            g = ds.get(idx)
            cohort_key = str(getattr(g, "cohort", "NA"))
            cohort_counts[cohort_key] = cohort_counts.get(cohort_key, 0) + 1
        except Exception:
            pass
    print("\n== Count by cohort in loader ==")
    total = 0
    for key in sorted(cohort_counts.keys()):
        val = cohort_counts[key]
        print(f"  {key:<7}: {val}")
        total += val
    print(f"  TOTAL  : {total}")

    return loader, sample_index, cohort_svs, cohort_geojson, cohort_pos_level


def build_sample_dict(loader: DataLoader) -> Dict[str, torch.Tensor]:
    table = {}
    for d in loader:
        sid = d.patient_id[0] if isinstance(d.patient_id, list) else d.patient_id
        table[str(sid).strip()] = d.to("cpu")
    return table


def get_sample(sample_dict: Dict[str, torch.Tensor], name: str):
    key = str(name).strip()
    if key in sample_dict:
        return sample_dict[key]
    key2 = canon_id(key)
    if key2 in sample_dict:
        return sample_dict[key2]
    key3 = key2.zfill(3)
    return sample_dict.get(key3, None)


@torch.no_grad()
def extract_all_data_for_analysis(model, loader, device: torch.device):
    """Dump cell/gene features & embeddings into DataFrames."""

    print("\n[SETUP 2/2] Extracting all raw features and embeddings...")
    model.eval()
    store = {
        "cell": {
            "feats": [],
            "embeds": [],
            "pos": [],
            "nid": [],
            "sample": [],
            "label": [],
            "cohort": [],
        },
        "gene": {
            "feats": [],
            "embeds": [],
            "nid": [],
            "sample": [],
            "label": [],
            "cohort": [],
        },
    }
    for d in tqdm(loader, desc="  Processing samples"):
        d = d.to(device)
        ce, ge = model.analysis_forward_with_gate(d)
        sid = d.patient_id[0] if isinstance(d.patient_id, list) else d.patient_id
        lbl = int(d.y.item())
        coh = d.cohort[0] if isinstance(d.cohort, list) else d.cohort

        if ce is not None and ce.numel() > 0:
            n = ce.size(0)
            store["cell"]["feats"].append(d["cell"].x.detach().cpu())
            store["cell"]["embeds"].append(ce.detach().cpu())
            if hasattr(d["cell"], "pos"):
                store["cell"]["pos"].append(d["cell"].pos.detach().cpu())
            else:
                store["cell"]["pos"].append(torch.full((n, 2), np.nan))
            store["cell"]["nid"].append(torch.arange(n))
            store["cell"]["sample"].extend([sid] * n)
            store["cell"]["label"].extend([lbl] * n)
            store["cell"]["cohort"].extend([coh] * n)

        if ge is not None and ge.numel() > 0:
            n = ge.size(0)
            store["gene"]["feats"].append(d["gene"].x.detach().cpu())
            store["gene"]["embeds"].append(ge.detach().cpu())
            store["gene"]["nid"].append(torch.arange(n))
            store["gene"]["sample"].extend([sid] * n)
            store["gene"]["label"].extend([lbl] * n)
            store["gene"]["cohort"].extend([coh] * n)

    dfs = {}
    for section in ["cell", "gene"]:
        if not store[section]["embeds"]:
            dfs[section] = pd.DataFrame()
            continue
        embeds = torch.cat(store[section]["embeds"]).numpy()
        df = pd.DataFrame(embeds, columns=[f"embed_{i}" for i in range(embeds.shape[1])])
        feats = torch.cat(store[section]["feats"]).numpy()
        col_prefix = "raw_feat_" if section == "cell" else "gene_expr_"
        feat_cols = [f"{col_prefix}{i}" for i in range(feats.shape[1])]
        df = pd.concat([pd.DataFrame(feats, columns=feat_cols), df], axis=1)
        nid = torch.cat(store[section]["nid"]).numpy()
        df["node_idx"] = nid
        df["sample_name"] = store[section]["sample"]
        df["label"] = store[section]["label"]
        df["cohort"] = store[section]["cohort"]
        if section == "cell":
            pos = torch.cat(store["cell"]["pos"]).numpy()
            if pos.shape[1] >= 2:
                df[["pos_x", "pos_y"]] = pos[:, :2]
        dfs[section] = df

    return dfs["cell"], dfs["gene"]
