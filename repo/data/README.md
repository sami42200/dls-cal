# Data

This directory holds:
- `raw/` — original Cricsheet YAML files (you'll need to download these)
- `parsed/` — parsed `matches.parquet` and `balls.parquet`
- `dls_audit_dataset.parquet` — synthetic interruptions with DLS predictions

**Important**: actual data files are NOT committed to this repo (see `.gitignore`). They're regenerated from public sources — the section below explains how.

---

## Option 1: Download from Cricsheet directly

```bash
# Create a place to put the data
mkdir -p data/raw

# ODIs (~75 MB)
wget https://cricsheet.org/downloads/odis_yaml.zip
unzip odis_yaml.zip -d data/raw/odis/
rm odis_yaml.zip

# T20Is (~125 MB)
wget https://cricsheet.org/downloads/t20s_yaml.zip
unzip t20s_yaml.zip -d data/raw/t20s/
rm t20s_yaml.zip

# Then parse
python src/parse_cricsheet.py \
    --odi-dir data/raw/odis \
    --t20-dir data/raw/t20s \
    --out data/parsed/
```

**Snapshot used in paper**: 5 March 2026. Cricsheet updates continuously, so re-downloading after this date will give you slightly more data (more recent matches). Numbers in the paper assume the snapshot.

---

## Option 2: Use the Kaggle mirror

Cricsheet is mirrored on Kaggle as the [Veerala Krishna Cricsheet dataset](https://www.kaggle.com/datasets/veeralakrishna/cricsheet-a-retrosheet-for-cricket). On Kaggle, mount it directly:

```python
ROOT = Path('/kaggle/input/cricsheet-a-retrosheet-for-cricket')
ODI_DIR = ROOT / 'odis'
T20_DIR = ROOT / 't20s'
```

This is what `notebooks/01_full_pipeline.ipynb` does.

---

## Option 3: Download our exact snapshot from Releases

We've packaged the parsed parquet files at the paper's exact snapshot:

```bash
wget https://github.com/YOUR-USERNAME/dls-cal/releases/download/v1.0/parsed_data.zip
unzip parsed_data.zip -d data/parsed/
```

Contents:
- `matches.parquet` (~500 KB)
- `balls.parquet` (~150 MB)

This is the recommended option for exact paper reproduction.

---

## Building the audit dataset

Once you have `matches.parquet` and `balls.parquet`:

```bash
python src/build_examples.py \
    --balls data/parsed/balls.parquet \
    --matches data/parsed/matches.parquet \
    --out data/dls_audit_dataset.parquet \
    --seed 42
```

Runtime: ~30 seconds. Output: ~233K rows of synthetic interruption examples with DLS predictions and temporal splits.

See [`docs/DATA_SCHEMA.md`](../docs/DATA_SCHEMA.md) for the full column reference.

---

## License

Cricsheet data is published under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). When using our parsed parquet files or downstream analyses, please credit Cricsheet:

> Rushe, S. (2024). Cricsheet: Structured ball-by-ball data for international cricket. https://cricsheet.org
