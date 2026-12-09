"""Build, check and load the Transcript Check data.

Run from the repository root:

    python -m transcript_check.data               # full build: MERIT + synthetic
    python -m transcript_check.data --synth-only  # no download, synthetic only
    python -m transcript_check.data --stub        # 20-row stub in data/stub/

The build always gives the same manifest for the same settings. It writes:

    data/images/*.png         the page images (ignored by Git)
    data/manifest.csv         doc_id,path,label,source,kind,group_id,split
    data/fingerprint.json     hash of the manifest and of every image
    reports/data_summary.json row counts by split, label, source and kind

Other parts of the project only need `load_manifest`, `get_split` and
`fingerprint`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections.abc import Iterable
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

from transcript_check import synth

COLUMNS = ["doc_id", "path", "label", "source", "kind", "group_id", "split"]
SPLITS = ("train", "val", "test")
SOURCES = ("merit", "synth")
ENV_PREFIX = "TCHECK_"


# ------------------------------------------------------------------ settings
@dataclass(frozen=True)
class DataSettings:
    """Data settings. Values come from configs/base.yaml and TCHECK_ variables.

    The defaults here are only used when a key is missing from the YAML file.
    """

    seed: int = 42
    images_dir: str = "data/images"
    manifest_path: str = "data/manifest.csv"
    fingerprint_path: str = "data/fingerprint.json"
    summary_path: str = "reports/data_summary.json"
    stub_dir: str = "data/stub"
    merit_dataset: str = "de-Rodrigo/merit"
    merit_config: str = "en-digital-seq"
    merit_split: str = "train"
    n_merit: int = 400
    n_synth_transcripts: int = 200
    n_synth_negatives: int = 600
    hard_negative_share: float = 0.6
    image_long_side: int = 1400
    split_fractions: dict[str, float] = field(
        default_factory=lambda: {"train": 0.6, "val": 0.2, "test": 0.2}
    )

    def __post_init__(self) -> None:
        if set(self.split_fractions) != set(SPLITS):
            raise ValueError(f"split_fractions must have exactly the keys {SPLITS}")
        if abs(sum(self.split_fractions.values()) - 1.0) > 1e-6:
            raise ValueError("split_fractions must add up to 1")
        if min(self.split_fractions.values()) <= 0:
            raise ValueError("every split fraction must be above 0")
        for name in ("n_merit", "n_synth_transcripts", "n_synth_negatives"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")
        if not 0.0 <= self.hard_negative_share <= 1.0:
            raise ValueError("hard_negative_share must be between 0 and 1")
        if self.image_long_side < 200:
            raise ValueError("image_long_side is too small to read")


def _coerce(name: str, raw: str, current: object) -> object:
    if isinstance(current, bool):
        return raw.lower() in {"1", "true", "yes"}
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, dict):
        return json.loads(raw)
    return raw


def load_settings(config_path: str | Path = "configs/base.yaml", **overrides) -> DataSettings:
    """Read settings: defaults, then the YAML file, then TCHECK_ env vars, then overrides.

    The YAML file holds a top-level `seed` and a `data:` block. An environment
    variable such as TCHECK_N_MERIT=100 replaces data.n_merit.
    """
    values: dict[str, object] = {}
    path = Path(config_path)
    if path.exists():
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if "seed" in doc:
            values["seed"] = doc["seed"]
        values.update(doc.get("data") or {})
    known = {f.name for f in fields(DataSettings)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown data settings in {path}: {sorted(unknown)}")
    base = DataSettings(**values)
    for f in fields(DataSettings):
        raw = os.environ.get(ENV_PREFIX + f.name.upper())
        if raw is not None:
            values[f.name] = _coerce(f.name, raw, getattr(base, f.name))
    values.update(overrides)
    return DataSettings(**values)


# -------------------------------------------------------------------- images
def _prepare(img: Image.Image, long_side: int) -> Image.Image:
    """Grey scale and one size for every page, so colour and size are no clue."""
    img = img.convert("L")
    scale = long_side / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    return img


def _save(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG", optimize=False)


# --------------------------------------------------------------------- MERIT
def merit_group_id(ground_truth: str) -> str:
    """Approximate the MERIT school template from a page's ground truth.

    MERIT does not name the school. The subjects on a page change from student
    to student, so they cannot identify a school. What a school's template
    fixes is the grade format (plain numbers or letter plus number) and which
    school years the page covers, so those two together stand in for the
    template. Pages from one group never go into two splits.
    """
    try:
        parse = json.loads(ground_truth).get("gt_parse", {})
    except (json.JSONDecodeError, AttributeError):
        return "merit-unknown"
    if not parse:
        return "merit-unknown"
    years = sorted(parse)
    grades = [str(r.get("grade", "")) for y in years for r in (parse[y] or [])]
    if all(g.replace(".", "", 1).isdigit() for g in grades if g):
        style = "number"
    elif any("-" in g and any(c.isdigit() for c in g) for g in grades):
        style = "letter+number"
    else:
        style = "letter"
    return f"merit-{style}-{'+'.join(y.replace('year_', 'y') for y in years)}"


def _iter_merit(settings: DataSettings) -> Iterable[dict]:
    """Stream MERIT rows so only the pages we keep are downloaded."""
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit(
            "The 'datasets' package is needed to download MERIT. Install the "
            "environment from environment.yml, or run with --synth-only."
        ) from exc
    stream = load_dataset(
        settings.merit_dataset, settings.merit_config, split=settings.merit_split, streaming=True
    )
    return stream


def build_merit(settings: DataSettings, root: Path) -> list[dict]:
    """Download the first n_merit MERIT pages (label 1) into the images folder."""
    rows: list[dict] = []
    if settings.n_merit == 0:
        return rows
    for i, item in enumerate(_iter_merit(settings)):
        if i >= settings.n_merit:
            break
        doc_id = f"m{i + 1:04d}"
        rel = f"{settings.images_dir}/{doc_id}.png"
        _save(_prepare(item["image"], settings.image_long_side), root / rel)
        rows.append(
            {
                "doc_id": doc_id,
                "path": rel,
                "label": 1,
                "source": "merit",
                "kind": "transcript",
                "group_id": merit_group_id(item["ground_truth"]),
            }
        )
        if (i + 1) % 50 == 0:
            print(f"  MERIT: {i + 1}/{settings.n_merit} pages")
    if len(rows) < settings.n_merit:
        print(f"  MERIT gave only {len(rows)} pages, fewer than the {settings.n_merit} asked for")
    return rows


# ----------------------------------------------------------------- synthetic
def build_synth(
    settings: DataSettings, root: Path, images_dir: str | None = None, prefix: str = "s"
) -> list[dict]:
    """Draw the synthetic transcripts and negatives into the images folder."""
    images_dir = images_dir or settings.images_dir
    kinds = synth.plan_kinds(
        settings.n_synth_transcripts, settings.n_synth_negatives, settings.hard_negative_share
    )
    rows = []
    for i, kind in enumerate(kinds):
        doc = synth.make_document(kind, i, settings.seed)
        doc_id = f"{prefix}{i + 1:04d}"
        rel = f"{images_dir}/{doc_id}.png"
        _save(_prepare(doc.image, settings.image_long_side), root / rel)
        rows.append(
            {
                "doc_id": doc_id,
                "path": rel,
                "label": doc.label,
                "source": "synth",
                "kind": doc.kind,
                "group_id": doc.group_id,
            }
        )
    return rows


# --------------------------------------------------------------------- split
def assign_splits(df: pd.DataFrame, fractions: dict[str, float], seed: int) -> pd.DataFrame:
    """Give every row a split, made once, grouped by group_id and stratified.

    Rows are taken in strata of (label, source). Inside a stratum the groups
    are shuffled with the seed and each whole group goes to the split that is
    furthest below its target share. A group therefore never appears in two
    splits, and every split gets both labels and both sources when there are
    enough groups.
    """
    labels_per_group = df.groupby("group_id")["label"].nunique()
    if (labels_per_group > 1).any():
        bad = labels_per_group[labels_per_group > 1].index.tolist()
        raise ValueError(f"groups with both labels cannot be split cleanly: {bad[:5]}")
    out = df.copy()
    out["split"] = ""
    rng = random.Random(seed)
    for _, stratum in out.groupby(["label", "source"], sort=True):
        sizes = stratum.groupby("group_id").size()
        groups = sorted(sizes.index)
        rng.shuffle(groups)
        total = int(sizes.sum())
        taken = dict.fromkeys(SPLITS, 0)
        for g in groups:
            # Fill the split that is most behind its target, in a fixed order
            # when two are equally behind.
            target = max(SPLITS, key=lambda s: fractions[s] * total - taken[s])
            out.loc[out["group_id"] == g, "split"] = target
            taken[target] += int(sizes[g])
    return out


# ------------------------------------------------------------ check and load
def validate_manifest(df: pd.DataFrame) -> pd.DataFrame:
    """Raise ValueError with a plain message when the manifest is not usable."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest is missing columns: {missing}")
    if df.empty:
        raise ValueError("manifest has no rows")
    if df["doc_id"].duplicated().any():
        raise ValueError("doc_id values must be unique")
    if not set(df["label"].unique()) <= {0, 1}:
        raise ValueError("label must be 0 or 1")
    if not set(df["split"].unique()) <= set(SPLITS):
        raise ValueError(f"split must be one of {SPLITS}")
    if not set(df["source"].unique()) <= set(SOURCES):
        raise ValueError(f"source must be one of {SOURCES}")
    groups_in_splits = df.groupby("group_id")["split"].nunique()
    if (groups_in_splits > 1).any():
        leaked = groups_in_splits[groups_in_splits > 1].index.tolist()
        raise ValueError(f"groups found in more than one split: {leaked[:5]}")
    return df


def load_manifest(path: str | Path = "data/manifest.csv") -> pd.DataFrame:
    """Read and check the manifest. This is what the other parts should call."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Build it with: python -m transcript_check.data")
    df = pd.read_csv(path, dtype={"doc_id": str, "group_id": str, "split": str})
    return validate_manifest(df)


def get_split(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Rows of one split. Use 'test' only once, for the chosen model."""
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}; use one of {SPLITS}")
    return df[df["split"] == name].reset_index(drop=True)


def _pixel_hash(path: Path) -> str:
    # Hash the pixels, not the PNG bytes, so a different zlib version on
    # another computer does not change the fingerprint.
    with Image.open(path) as img:
        img = img.convert("L")
        h = hashlib.sha256(f"{img.size}".encode())
        h.update(img.tobytes())
    return h.hexdigest()


def file_hashes(df: pd.DataFrame, root: str | Path = ".") -> dict[str, str]:
    root = Path(root)
    return {row.doc_id: _pixel_hash(root / row.path) for row in df.itertuples()}


def fingerprint(df: pd.DataFrame, root: str | Path = ".", hashes: dict | None = None) -> str:
    """One SHA-256 for the manifest rows and the pixels of every image.

    It changes if any row, label, split or image changes. Store it with every
    model version so a result can be traced to the exact data it used.
    """
    hashes = hashes if hashes is not None else file_hashes(df, root)
    h = hashlib.sha256()
    for row in df.sort_values("doc_id")[COLUMNS].itertuples(index=False):
        h.update("|".join(str(v) for v in row).encode())
        h.update(hashes[row.doc_id].encode())
    return h.hexdigest()


def summarise(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "by_label": {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "by_split_label": {
            f"{s}/{lab}": int(n) for (s, lab), n in df.groupby(["split", "label"]).size().items()
        },
        "by_source_label": {
            f"{s}/{lab}": int(n) for (s, lab), n in df.groupby(["source", "label"]).size().items()
        },
        "by_kind": {k: int(v) for k, v in df["kind"].value_counts().sort_index().items()},
        "groups": int(df["group_id"].nunique()),
        "groups_by_source": {
            k: int(v) for k, v in df.groupby("source")["group_id"].nunique().items()
        },
    }


# --------------------------------------------------------------------- build
def build(settings: DataSettings, root: str | Path = ".", synth_only: bool = False) -> pd.DataFrame:
    """Rebuild the images, the manifest, the fingerprint and the summary."""
    root = Path(root)
    rows = [] if synth_only else build_merit(settings, root)
    rows += build_synth(settings, root)
    df = pd.DataFrame(rows)
    df = assign_splits(df, settings.split_fractions, settings.seed)[COLUMNS]
    validate_manifest(df)
    manifest = root / settings.manifest_path
    manifest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest, index=False)
    hashes = file_hashes(df, root)
    fp = {"fingerprint": fingerprint(df, root, hashes), "rows": len(df), "files": hashes}
    (root / settings.fingerprint_path).write_text(json.dumps(fp, indent=1), encoding="utf-8")
    summary = summarise(df) | {"fingerprint": fp["fingerprint"], "synth_only": synth_only}
    out = root / settings.summary_path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return df


def build_stub(settings: DataSettings, root: str | Path = ".") -> pd.DataFrame:
    """A 20-row synthetic manifest (10 of each label) for other parts to code against.

    It lives in data/stub/ with its images, small enough to commit, so P2, P3
    and P4 can start before the full data exists.
    """
    root = Path(root)
    stub = replace(settings, n_synth_transcripts=10, n_synth_negatives=10)
    rows = build_synth(stub, root, images_dir=f"{settings.stub_dir}/images", prefix="x")
    df = assign_splits(pd.DataFrame(rows), settings.split_fractions, settings.seed)[COLUMNS]
    validate_manifest(df)
    (root / settings.stub_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(root / settings.stub_dir / "manifest.csv", index=False)
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the Transcript Check data.")
    parser.add_argument("--config", default="configs/base.yaml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synth-only", action="store_true", help="skip the MERIT download")
    mode.add_argument("--stub", action="store_true", help="write the 20-row stub only")
    args = parser.parse_args(argv)
    settings = load_settings(args.config)
    if args.stub:
        df = build_stub(settings)
        print(f"Stub manifest: {len(df)} rows in {settings.stub_dir}/manifest.csv")
        return
    df = build(settings, synth_only=args.synth_only)
    summary = summarise(df)
    print(f"Manifest: {settings.manifest_path}  rows={len(df)}  groups={summary['groups']}")
    print("By split and label:", summary["by_split_label"])
    print("By source and label:", summary["by_source_label"])
    print("Fingerprint:", json.loads(Path(settings.fingerprint_path).read_text())["fingerprint"])
    print("First rows:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
