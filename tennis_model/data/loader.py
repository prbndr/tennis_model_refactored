"""
Data loading utilities for tennis match data.
"""

import glob
import re
from typing import List, Optional
from pathlib import Path

import pandas as pd
import numpy as np


def _norm_col(c: str) -> str:
    """Normalize column name for flexible matching."""
    return re.sub(r"[^a-z0-9]+", "", str(c).lower())


def make_tourney_date(year: int, slam: str) -> pd.Timestamp:
    """Generate approximate tournament start date."""
    slam_months = {
        "ausopen": 1,
        "frenchopen": 5,
        "wimbledon": 6,
        "usopen": 8,
    }
    month = slam_months.get(slam.lower(), 1)
    day = 15 if slam.lower() != "usopen" else 25
    return pd.Timestamp(year=year, month=month, day=day)


def load_matches(files: List[str]) -> pd.DataFrame:
    """
    Load and canonicalize match metadata from multiple CSV files.
    
    Handles varying column names across files and extracts metadata from filenames.
    
    Parameters
    ----------
    files : List[str]
        Paths to match CSV files
        
    Returns
    -------
    pd.DataFrame
        Canonical match dataframe with columns:
        - match_id
        - player1, player2
        - p1id, p2id (player IDs)
        - winner
        - year, slam
        - source_file
    """
    out = []
    
    for f in files:
        df = pd.read_csv(f, low_memory=False)
        df["source_file"] = Path(f).name
        
        # Extract metadata from filename: 2012-wimbledon-matches.csv
        m = re.match(r"(?P<year>\d{4})-(?P<slam>[a-z]+)-matches\.csv", df["source_file"].iloc[0])
        year_from_file = int(m.group("year")) if m else None
        slam_from_file = m.group("slam") if m else None
        
        # Map normalized column names to actual column names
        n2c = {_norm_col(c): c for c in df.columns}
        
        def pick(*candidates):
            """Pick first available column from candidates."""
            for k in candidates:
                if k in n2c:
                    return n2c[k]
            return None
        
        # Find columns with flexible naming
        col_match_id = pick("matchid", "match_id", "match")
        col_p1 = pick("player1", "p1", "playerone")
        col_p2 = pick("player2", "p2", "playertwo")
        col_winner = pick("winner", "winnername")
        col_p1id = pick("player1id", "p1id")
        col_p2id = pick("player2id", "p2id")
        col_event = pick("eventname", "event_name", "event")
        
        if col_match_id is None:
            raise ValueError(f"Could not find match_id column in {f}. Columns={df.columns.tolist()}")
        
        # Build canonical frame
        keep = pd.DataFrame({
            "match_id": df[col_match_id].astype(str),
            "player1": df[col_p1] if col_p1 else pd.NA,
            "player2": df[col_p2] if col_p2 else pd.NA,
            "winner": df[col_winner] if col_winner else pd.NA,
            "p1id": df[col_p1id] if col_p1id else pd.NA,
            "p2id": df[col_p2id] if col_p2id else pd.NA,
            "event_name": df[col_event] if col_event else pd.NA,
            "source_file": df["source_file"],
        })
        
        # Add year/slam from columns if present, else from filename
        col_year = pick("year")
        col_slam = pick("slam")
        keep["year"] = df[col_year] if col_year else year_from_file
        keep["slam"] = df[col_slam] if col_slam else slam_from_file
        
        out.append(keep)
    
    matches = pd.concat(out, ignore_index=True)
    
    # Canonical dtypes
    matches["match_id"] = matches["match_id"].astype(str)
    matches["year"] = pd.to_numeric(matches["year"], errors="coerce").astype("Int64")
    matches["slam"] = matches["slam"].astype("string")
    
    return matches


def load_points(files: List[str], matches: pd.DataFrame) -> pd.DataFrame:
    """
    Load and canonicalize point-by-point data, merging with match metadata.
    
    Parameters
    ----------
    files : List[str]
        Paths to point CSV files
    matches : pd.DataFrame
        Match metadata from load_matches()
        
    Returns
    -------
    pd.DataFrame
        Point-level dataframe with match context merged
    """
    dfs = []
    for f in files:
        df = pd.read_csv(f, low_memory=False)
        df["source_file"] = Path(f).name
        dfs.append(df)
    
    points = pd.concat(dfs, ignore_index=True)
    points["match_id"] = points["match_id"].astype(str)
    
    # Canonicalize column names
    points = points.rename(columns={
        "SetNo": "set_no",
        "GameNo": "game_no",
        "PointNumber": "pt_no",
        "PointServer": "server_raw",
        "PointWinner": "pt_winner_raw",
    })
    
    # Validate required columns
    req_cols = ["match_id", "set_no", "game_no", "pt_no", "server_raw", "pt_winner_raw"]
    missing = [c for c in req_cols if c not in points.columns]
    if missing:
        raise ValueError(f"Points missing columns: {missing}")
    
    # Merge match context (but NOT winner to avoid leakage)
    merge_cols = ["match_id", "player1", "player2"]
    if "p1id" in matches.columns and "p2id" in matches.columns:
        merge_cols += ["p1id", "p2id"]
    
    points = points.merge(matches[merge_cols], on="match_id", how="left")
    
    # Add temporal metadata from filenames
    file_meta = pd.DataFrame({"source_file": sorted(points["source_file"].unique())})
    mm = file_meta["source_file"].str.extract(r"(?P<year>\d{4})-(?P<slam>[a-z]+)-points\.csv")
    file_meta["year"] = pd.to_numeric(mm["year"], errors="coerce").astype(int)
    file_meta["slam"] = mm["slam"].astype(str)
    file_meta["tourney_date"] = [
        make_tourney_date(int(y), s) for y, s in zip(file_meta["year"], file_meta["slam"])
    ]
    
    points = points.merge(file_meta, on="source_file", how="left")
    
    # Keep only rows with valid player names
    points = points.dropna(subset=["player1", "player2"]).copy()
    
    # Create canonical player keys (use names)
    points["p1key"] = points["player1"].astype(str)
    points["p2key"] = points["player2"].astype(str)
    
    # Coerce sort keys to numeric
    for c in ["set_no", "game_no", "pt_no"]:
        points[c] = pd.to_numeric(points[c], errors="coerce")
    points = points.dropna(subset=["set_no", "game_no", "pt_no"]).copy()
    
    # Sort chronologically
    points = points.sort_values(
        ["tourney_date", "match_id", "set_no", "game_no", "pt_no"],
        kind="mergesort"
    ).reset_index(drop=True)
    
    return points


def load_data(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to load both matches and points.
    
    Parameters
    ----------
    data_dir : str
        Directory containing *-matches.csv and *-points.csv files
        
    Returns
    -------
    matches : pd.DataFrame
        Match metadata
    points : pd.DataFrame
        Point-by-point data with match context
    """
    matches_files = sorted(glob.glob(f"{data_dir}/*-matches.csv"))
    points_files = sorted(glob.glob(f"{data_dir}/*-points.csv"))
    
    if not matches_files:
        raise ValueError(f"No match files found in {data_dir}")
    if not points_files:
        raise ValueError(f"No point files found in {data_dir}")
    
    print(f"Loading {len(matches_files)} match files and {len(points_files)} point files...")
    
    matches = load_matches(matches_files)
    points = load_points(points_files, matches)
    
    print(f"Loaded {len(matches)} matches, {len(points)} points")
    print(f"Date range: {points['tourney_date'].min()} to {points['tourney_date'].max()}")
    
    return matches, points
