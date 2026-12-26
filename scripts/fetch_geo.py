import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "sle_cohort.csv"
GENES = ["IFIT3", "IFIH1", "CXCL10", "STAT2"]
TARGET = "Label"


def clean_cohort(df: pd.DataFrame) -> pd.DataFrame:
    required = set(GENES + [TARGET])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df.copy()
    if out[TARGET].dtype == object:
        mapping = {"sle": 1, "lupus": 1, "patient": 1, "healthy": 0, "control": 0}
        out[TARGET] = out[TARGET].astype(str).str.strip().str.lower().map(mapping)

    out = out.dropna(subset=GENES + [TARGET]).copy()
    out[TARGET] = out[TARGET].astype(int)

    if set(out[TARGET].unique()) != {0, 1}:
        raise ValueError(f"Target column must be binary (0/1), got {out[TARGET].unique()}")

    for g in GENES:
        out[g] = pd.to_numeric(out[g], errors="raise").astype(float)

    return out.reset_index(drop=True)


def load_cohort(path: Path = DEFAULT_OUT) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python scripts/fetch_geo.py --simulate` "
            "or `python scripts/fetch_geo.py --geo GSE61635`."
        )
    return clean_cohort(pd.read_csv(path))


def simulate_cohort(n_samples: int = 600, seed: int = 42, out_path: Path = DEFAULT_OUT) -> pd.DataFrame:
    """Generate a synthetic log2 ISG cohort with realistic overlap between SLE and Healthy.

    Models a shared Type I interferon factor where ~20% of SLE samples are IFN-low
    and ~12% of healthy controls show mild transient IFN elevation. Diagnostic scores
    like SLEDAI are intentionally left out to avoid target leakage.
    """
    rng = np.random.default_rng(seed)
    n_sle = n_samples // 2
    n_healthy = n_samples - n_sle

    sle_high = rng.random(n_sle) < 0.80
    z_sle = np.where(
        sle_high,
        rng.normal(2.15, 0.85, size=n_sle),
        rng.normal(0.45, 0.65, size=n_sle),
    )

    healthy_mild = rng.random(n_healthy) < 0.12
    z_healthy = np.where(
        healthy_mild,
        rng.normal(1.10, 0.55, size=n_healthy),
        rng.normal(0.00, 0.60, size=n_healthy),
    )

    z = np.concatenate([z_sle, z_healthy])
    labels = np.concatenate([np.ones(n_sle, dtype=int), np.zeros(n_healthy, dtype=int)])

    params = {
        "IFIT3": (6.8, 0.95, 0.90),
        "IFIH1": (7.2, 0.72, 0.88),
        "CXCL10": (5.9, 0.88, 1.05),
        "STAT2": (7.6, 0.65, 0.82),
    }

    rows = {"Sample_ID": [f"SIM_{i:04d}" for i in range(1, n_samples + 1)]}
    for gene, (base, loading, noise) in params.items():
        vals = base + loading * z + rng.normal(0.0, noise, size=n_samples)
        rows[gene] = np.round(np.clip(vals, 2.0, 15.0), 4)
    rows[TARGET] = labels

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df = clean_cohort(df)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def _parse_geo_label(metadata: dict) -> int | None:
    parts = []
    for k in ("title", "source_name_ch1", "characteristics_ch1", "description"):
        parts.extend(metadata.get(k, []))
    text = " ".join(parts).lower()

    if "healthy control" in text or "normal control" in text:
        return 0
    is_healthy = any(w in text for w in ("healthy", "control", "normal donor"))
    is_sle = any(w in text for w in ("systemic lupus erythematosus", "sle", "lupus"))

    if is_healthy and not is_sle:
        return 0
    if is_sle and not is_healthy:
        return 1
    return None


def fetch_geo(accession: str = "GSE61635", out_path: Path = DEFAULT_OUT) -> pd.DataFrame:
    """Download an NCBI GEO microarray series and extract median log2 values for the 4 ISGs."""
    try:
        import GEOparse
    except ImportError as err:
        raise SystemExit("GEOparse is not installed. Run: pip install GEOparse") from err

    cache_dir = ROOT / "data" / "geo_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    gse = GEOparse.get_GEO(geo=accession, destdir=str(cache_dir), silent=True)

    probe_to_gene = {}
    targets = set(GENES)
    for gpl in gse.gpls.values():
        tbl = gpl.table
        sym_col = next(
            (c for c in tbl.columns if c.lower() in {"gene symbol", "gene_symbol", "symbol"}),
            None,
        )
        if sym_col is None or "ID" not in tbl.columns:
            continue
        for pid, raw_sym in zip(tbl["ID"], tbl[sym_col]):
            if pd.isna(raw_sym):
                continue
            symbols = [s.strip().upper() for s in str(raw_sym).replace("///", ";").split(";")]
            for s in symbols:
                if s in targets:
                    probe_to_gene[str(pid)] = s
                    break

    if not probe_to_gene:
        raise RuntimeError(f"No probes matched {GENES} in {accession}.")

    records = []
    for gsm_id, gsm in gse.gsms.items():
        label = _parse_geo_label(gsm.metadata)
        if label is None or gsm.table.empty:
            continue
        if "ID_REF" not in gsm.table.columns or "VALUE" not in gsm.table.columns:
            continue

        sub = gsm.table[gsm.table["ID_REF"].astype(str).isin(probe_to_gene)].copy()
        if sub.empty:
            continue
        sub["Gene"] = sub["ID_REF"].astype(str).map(probe_to_gene)
        sub["VALUE"] = pd.to_numeric(sub["VALUE"], errors="coerce")
        medians = sub.groupby("Gene")["VALUE"].median().to_dict()

        if all(g in medians and pd.notna(medians[g]) for g in GENES):
            rec = {"Sample_ID": gsm_id, TARGET: label}
            for g in GENES:
                rec[g] = float(medians[g])
            records.append(rec)

    if len(records) < 20:
        raise RuntimeError(f"Extracted only {len(records)} labeled samples from {accession}.")

    df = pd.DataFrame(records)[["Sample_ID", *GENES, TARGET]]

    # Log-transform if raw linear intensities were provided
    if df[GENES].max().max() > 30.0:
        for g in GENES:
            df[g] = np.log2(np.clip(df[g], 0.0, None) + 1.0)

    df = clean_cohort(df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare 4-gene SLE expression dataset.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--simulate", action="store_true", help="Generate synthetic benchmark cohort")
    group.add_argument("--geo", type=str, help="Download real NCBI GEO series (e.g. GSE61635)")
    parser.add_argument("--n-samples", type=int, default=600)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if args.simulate:
        data = simulate_cohort(n_samples=args.n_samples, out_path=args.out)
        print(f"Saved simulated cohort ({len(data)} samples) to {args.out}")
    else:
        data = fetch_geo(accession=args.geo, out_path=args.out)
        print(f"Saved {args.geo} ({len(data)} samples) to {args.out}")
