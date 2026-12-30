"""Exercise the patch-to-graph coordinate convention without patient data."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image

from stage1.stage1_patch_extract import extract_patches_from_mask
from stage1.stage1_IRSVGs_predictor import ImageDataset, save_predictions
from stage2 import stage2_os_training as os_graph
from stage2 import stage2_pCR_training as pcr_graph
from stage2.graph_io import check_connections
from torch_geometric.data import HeteroData


class Slide:
    level_count = 3
    level_downsamples = (1, 2, 128)

    def read_region(self, position, level, size):
        return Image.new("RGB", size)

    def close(self):
        pass


class GraphTests(unittest.TestCase):
    def test_patch_centers_and_bidirectional_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slide = "sample_with_underscores"
            (root / f"{slide}.svs").touch()
            mask = np.zeros((32, 44), dtype=bool)
            mask[16:24, 32:40] = True
            folder = root / "patches" / slide
            count = extract_patches_from_mask(Slide(), mask, slide, 2, 1, 512, folder, 1.0)
            self.assertEqual(count, 4)
            positions = sorted(ImageDataset._extract_coords(x.stem) for x in folder.glob("*.jpg"))
            self.assertEqual(positions, [(2176, 1152), (2176, 1408), (2432, 1152), (2432, 1408)])
            xy = torch.tensor(positions)
            save_predictions(torch.zeros(4, 215), xy, slide, root)
            cells = pd.DataFrame(np.zeros((4, 69)), columns=[f"feature_{j}" for j in range(69)])
            cells["type"] = "Neoplastic"
            cells["Identifier.CentoidX_Global"] = xy[:, 0].numpy() * 2
            cells["Identifier.CentoidY_Global"] = xy[:, 1].numpy() * 2
            cell_dir = root / slide / "nuclei"
            cell_dir.mkdir(parents=True)
            cells.to_csv(
                cell_dir / "all_nuclei_features_full_slide_sliding_window_robust_scaled.csv", index=False
            )
            labels = root / "labels.csv"
            labels.write_text(f"Patient,Responder\n{slide},1\n")
            for task, module in (("os", os_graph), ("pcr", pcr_graph)):
                with self.subTest(task=task), patch.object(module, "OpenSlide", return_value=Slide()):
                    dataset = module.ProcessedImageDataset(
                        root=str(root / task),
                        nucle_root=str(root),
                        gene_root=str(root),
                        svs_root=str(root),
                        label_root=str(labels) if task == "pcr" else None,
                    )
                    self.assertEqual(len(dataset), 1)
                    if task == "os":
                        dataset.set_cg_sampling_mode("eval")
                    g = dataset[0]
                    check_connections(g)
                    self.assertEqual(g["cell"].x.shape, (4, 74))
                    self.assertTrue(torch.equal(g["cell"].pos, g["gene"].pos))
                    cg = g["cell", "c_g", "gene"].edge_index
                    self.assertEqual(cg.size(1), 16)
                    self.assertTrue(torch.equal(cg.flip(0), g["gene", "g_c", "cell"].edge_index))
                    self.assertTrue(torch.isfinite(g["cell", "c_g", "gene"].edge_attr).all())

    def test_disconnected_graph(self):
        with self.assertRaisesRegex(ValueError, "coordinate"):
            check_connections(HeteroData())


if __name__ == "__main__":
    unittest.main()
