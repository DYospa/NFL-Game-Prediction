"""Load yearly play CSVs for exploration, with optional export to disk."""

import argparse
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_FILE = BASE_DIR / "archive" / "2010_2026_plays.csv"
YEARS = tuple(range(2010, 2027))


def find_csv_file(filename, data_dir=BASE_DIR):
    """Find one yearly file recursively; reject ambiguous duplicate copies."""
    matches = sorted(
        path for path in Path(data_dir).rglob(filename)
        if path.is_file()
        and not {".git", ".venv", "__pycache__"}.intersection(
            path.relative_to(data_dir).parts
        )
    )
    if len(matches) > 1:
        raise ValueError(f"Multiple copies of {filename}; choose a narrower data_dir: {matches}")
    return matches[0] if matches else None


def merge_plays(data_dir=BASE_DIR, output_path=None, years=YEARS, *, verbose=True):
    """Return merged play data; write a CSV only when output_path is provided.

    Missing years are skipped. No files returns an empty DataFrame. Read errors
    and duplicate yearly files raise rather than silently producing partial data.
    Columns align by name, with NA where yearly schemas differ.
    source_year records the filename's year, not an inferred game date.
    """
    data_dir = Path(data_dir).expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Play-data directory does not exist: {data_dir}")
    frames, missing, sources = [], [], []
    for year in dict.fromkeys(years):
        filename = f"{year}_plays.csv"
        path = find_csv_file(filename, data_dir)
        if path is None:
            missing.append(year)
            continue
        frame = pd.read_csv(path, low_memory=False)
        frame["source_year"] = year
        frames.append(frame)
        sources.append(str(path))
        if verbose:
            print(f"Loaded {filename}: {len(frame):,} rows")

    merged = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    merged.attrs.update(source_files=sources, missing_years=missing)
    if verbose:
        print(f"Missing years: {', '.join(map(str, missing)) or 'none'}")
        print(f"Merged {len(frames)} files: {len(merged):,} rows, {len(merged.columns)} columns")
    if frames and output_path is not None:
        output_path = Path(output_path).expanduser().resolve()
        if output_path in {Path(source) for source in sources}:
            raise ValueError("The output path must not overwrite a yearly input file.")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(output_path, index=False)
        if verbose:
            print(f"Saved to: {output_path}")
    return merged


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge yearly NFL play CSV files.")
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR,
                        help="Folder containing YEAR_plays.csv files (searched recursively).")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_FILE.parent,
                        help="Folder for the merged CSV.")
    args = parser.parse_args()
    merge_plays(args.data_dir, args.output_dir / OUTPUT_FILE.name)
