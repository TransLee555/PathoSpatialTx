# PathoSpatialTx

PathoSpatialTx studies the spatial organization of breast tumors in H&E whole-slide images. It combines cell morphology with inferred expression of 215 immune-related genes in a heterogeneous graph. The graph models predict pathologic complete response (pCR) and overall survival (OS). The analysis scripts map learned tissue archetypes back to the slide.

## Setup

Run the commands from the repository root. The environment targets Linux x86-64 with PyTorch 2.2 and CUDA 11.8.

```bash
conda env create -f environment.yml
conda activate pathospatialtx
python -m unittest discover -s tests
```

Download the [trained weights from Zenodo](https://doi.org/10.5281/zenodo.18253119) into `checkpoints/`. Stage 1 also uses [CONCH](https://huggingface.co/MahmoodLab/conch). Request access and authenticate with Hugging Face, or pass a downloaded weight file to `--conch-checkpoint`.

| Checkpoint | Output |
| --- | --- |
| `stage1_IRSVGs_predictor.pth` | Gene expression per patch |
| `stage2_pCR_predict.pt` | Slide-level pCR score |
| `stage2_os_predict.pth` | Survival risk across five time intervals |

## Inputs

Use the same slide name for the SVS file, [CellViT](https://github.com/TIO-IKIM/CellViT) segmentation directory and pCR label. The commands below use these relative paths.

```text
data/
  slides/<slide>.svs
  cells/<slide>/cell_detection/cells.geojson
  pcr.csv
  survival.csv
```

The pCR CSV has two columns, `Patient` and `Responder` (1 or 0). The optional OS CSV has columns `PatientID`, `T` (days) and `E` (1 for an event, 0 for censoring). The OS loader matches the first 12 characters of the slide name. Use separate input directories for different cohorts.

## 1. Estimate gene expression

```bash
python stage1/stage1_patch_extract.py \
  --root data/slides --output-dir work/tiles --patch-size 512 --level 1

python stage1/stage1_IRSVGs_predictor.py \
  --patch-root work/tiles --output-dir work/genes \
  --model-checkpoint checkpoints/stage1_IRSVGs_predictor.pth \
  --gene-columns gene_ensembl_ids.txt --use-edge-attr
```

Patch names end in `_L1_X_Y.jpg`. The first column of each expression CSV records the same patch center as `X_Y` in level-1 pixels. Single-level slides use level 0. Start a new work directory when changing the patch grid, slide set or encoder. Do not reuse patches named in tissue-mask coordinates.

## 2. Build cell–gene graphs and predict outcomes

```bash
python stage2/stage2_cell_feature_extract.py \
  --cell-output-dir data/cells --svs-dir data/slides

python stage2/stage2_pCR_predict.py \
  --root-dir work/pcr --cell-output-dir data/cells \
  --gene-dir work/genes --svs-dir data/slides --label-file data/pcr.csv \
  --checkpoint checkpoints/stage2_pCR_predict.pt \
  --prediction-output results/pcr/scores.csv

python stage2/stage2_os_predict.py \
  --root-dir work/os --cell-output-dir data/cells \
  --gene-dir work/genes --svs-dir data/slides \
  --checkpoint checkpoints/stage2_os_predict.pth \
  --prediction-output results/os/scores.csv
```

Run the command for the endpoint of interest. Add `--label-file data/survival.csv` to evaluate OS. If you change the patch width, pass the same width in level-0 pixels to `--patch-size-level0` when building graphs. Keep OS edge shards with the graph cache.

The released models use 74 features per cell, 215 per gene node, five shared prototypes and one bidirectional cell–gene layer. Use the training scripts in `stage1/` and `stage2/` for new fits. Each script lists its options with `--help`.

## 3. Analyze tissue archetypes

Edit the cohort JSON files to match the data and graph directories. The example OS configuration includes survival annotations.

```bash
python stage3/stage3_pCR_archetypes_analysis.py \
  --cohort-config pCR_cohorts.json --gene-id-path gene_ensembl_ids.txt

python stage3/stage3_OS_archetypes_analysis.py \
  --cohort-config os_cohort.json --gene-id-path gene_ensembl_ids.txt
```

For downstream transcriptomic analysis, `stage3/map_signatures.R` maps gene identifiers and `stage3/validate_archetypes.R` compares archetype signatures with single-cell and bulk expression data. Its response analysis uses pCR labels. These scripts require R and separate transcriptomic inputs.

## License and attribution

PathoSpatialTx is available for noncommercial research under [CC BY-NC 4.0](LICENSE). The bundled [CONCH source](https://github.com/mahmoodlab/CONCH) retains its [license](CONCH_main/LICENSE). Please cite the PathoSpatialTx study, the upstream methods and the cohorts used in your analysis.
