# Curriculum metric learning (NLP)

## What this project is

This repository trains a **supervised embedding model** for **tabular text**: several columns (language, category, title, description, coordinates, etc.) are turned into one string per row, encoded with a **Hugging Face transformer**, pooled to a fixed vector, then mapped through a small **neck** to an **embedding space**. Training uses **ArcFace** (additive angular margin) so embeddings are pushed into a geometry that separates **classes** (whatever you put in the label column)—useful for **similarity search**, **nearest-neighbour retrieval**, or as features for downstream ranking.

In short: **encoder + ArcFace = class-discriminative sentence(-like) embeddings** from structured text fields, not a generative or RAG stack.

## Layout

| Path | Role |
|------|------|
| `train.py` | CLI: load YAML, train, save `checkpoint.pth` under `output/<experiment_name>/`. |
| `curriculum/dataset.py` | `FeedbackCurriculumDataset`: CSV → labels + tokenized tensors; text concatenation rules; optional latitude/longitude-style formatting for column names containing `tude`. |
| `curriculum/model.py` | `CurriculumMetricModel`: `AutoModel` backbone, GeM or `[CLS]` pooling, linear+BatchNorm neck, ArcFace loss. |

`data/` and `output/` are intended as local directories (see `.gitignore`).

## Dependencies

- Python 3, **PyTorch** with **CUDA** (training targets `cuda:0` in `train.py`).
- **transformers**, **pandas**, **NumPy**, **scikit-learn**, **PyYAML**, **tqdm**.

Install versions that match your GPU and CUDA stack; this repo does not ship a lockfile.

## Data and labels

- **Training CSV** path: `dataset.train_dataframe` in the YAML (e.g. `data/train.csv`).
- **`dataset.label_columns`**: name of the **target column** (one column; encoded with `LabelEncoder`). Multi-column labels are not supported as-is.
- **`dataset.text_column`**: list of column names joined into the text fed to the tokenizer. Entries equal to the string `"None"` are skipped.

If a text column name contains **`tude`** (e.g. latitude/longitude), values are formatted with a digit grouping helper. **`dataset.coordinate_digits`** controls how many characters of each fractional part are used; if omitted, it defaults to **32** (see `format_tabular_text` in `curriculum/dataset.py`).

## Configuration (YAML)

Pass a config file with **`-C` / `--config`** (required). Top-level keys become nested `SimpleNamespace` objects.

Important fields:

- **`experiment_name`**: subdirectory under `output/` for checkpoints.
- **`architecture.backbone`**: model id for `AutoModel.from_pretrained`.
- **`architecture.pool`**: must be exactly **`GeM`** or **`[CLS] token`** (see `NLPPoolings` in `curriculum/model.py`). Unknown values raise a clear error at model construction.
- **`architecture.embedding_size`**, **`architecture.intermediate_dropout`**, **`architecture.dropout`**, etc.
- **`tokenizer`**: `max_length`, `lowercase`, **`padding_quantile`** (used to trim padded tokens before the backbone; `1.0` keeps full length).
- **`training.loss_function`**: **`ArcFaceLossAdaptiveMargin`** or anything else selects **`ArcFaceLoss`** (string match is exact for the adaptive variant).
- **`training`**: batch size, epochs, AdamW LRs, `differential_learning_rate_layers`, ArcFace `arcface_scale` / `arcface_margin`, warmup, `mixed_precision_training`, etc.
- **`environment`**: `seed` (`-1` → random), `number_of_workers`, etc.

**Text joining:** for **XLM-RoBERTa** backbones, fields are joined with **two** separator tokens between columns (empty segment); otherwise a **single** separator is used. This replaces an older check that looked for `"All [CLS]"` inside `pool`, which never matched the actual pool string `"[CLS] token"` and was redundant with the default branch.

## Training

Run from the **repository root** so `import curriculum` resolves:

```bash
python train.py -C path/to/config.yaml
```

Example batch of configs:

```bash
for cfg in configs/*.yaml; do python train.py -C "$cfg"; done
```

Each epoch overwrites:

```text
output/<experiment_name>/checkpoint.pth
```

with a dict containing at least `{"model": state_dict}`.

`train.py` only runs training code when executed as **`__main__`**; importing the module no longer reads a config file (that used to happen at import time and broke tooling).

## Model API notes

- **`model.train()`**: forward returns `loss` from ArcFace; `embeddings` are not added to the output dict.
- **`model.eval()`**: `loss` is a zero tensor on the embedding device; **`embeddings`** are included in the output dict for inference. The adaptive ArcFace path keeps auxiliary tensors on **`embeddings.device`** (not a hard-coded CUDA id).

The dataset’s **`mode`** argument is accepted for API symmetry but **not** used inside `FeedbackCurriculumDataset` today.

## License

See `LICENSE` in the repository root.
