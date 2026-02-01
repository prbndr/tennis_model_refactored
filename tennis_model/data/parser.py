"""
Utilities for parsing tennis point data.
"""

import numpy as np
import pandas as pd


def to_side(series: pd.Series) -> pd.Series:
    """
    Convert server_raw / pt_winner_raw to side 1 or 2 (Int64).
    
    Handles various encodings: 1, 2, 1.0, 2.0, '1', '2', '1.0', '2.0'
    Anything else becomes <NA>.
    
    Parameters
    ----------
    series : pd.Series
        Raw server or winner encoding
        
    Returns
    -------
    pd.Series
        Side as Int64 (1 or 2, or <NA>)
    """
    s = series.astype("string").str.strip()
    s = s.str.replace(r"\.0$", "", regex=True)
    out = pd.to_numeric(s, errors="coerce").astype("Int64")
    return out.where(out.isin([1, 2]))


def score_to_pts(x) -> int | None:
    """
    Map tennis point score strings to integer count within game.
    
    Parameters
    ----------
    x : str or numeric
        Score string like '0', '15', '30', '40', 'AD'
        
    Returns
    -------
    int or None
        Point count (0-4), or None if invalid
        
    Examples
    --------
    >>> score_to_pts('0')
    0
    >>> score_to_pts('15')
    1
    >>> score_to_pts('40')
    3
    >>> score_to_pts('AD')
    4
    """
    if pd.isna(x):
        return None
    s = str(x).strip().upper()
    if s in {"0", "LOVE"}:
        return 0
    if s == "15":
        return 1
    if s == "30":
        return 2
    if s == "40":
        return 3
    if s in {"AD", "A"}:
        return 4
    return None


def parse_point_winner(points: pd.DataFrame) -> pd.DataFrame:
    """
    Parse server and point winner, mapping to player keys.
    
    Adds columns:
    - server_key: player name who served
    - returner_key: player name who returned
    - pt_winner_key: player name who won point
    - server_won_point: 1 if server won, 0 otherwise
    
    Parameters
    ----------
    points : pd.DataFrame
        Must have: server_raw, pt_winner_raw, p1key, p2key
        
    Returns
    -------
    pd.DataFrame
        Points with parsed server/winner columns
    """
    df = points.copy()
    
    # Ensure canonical player keys exist
    if "p1key" not in df.columns or "p2key" not in df.columns:
        raise ValueError("Points must have p1key and p2key columns")
    
    df["p1key"] = df["p1key"].astype(str)
    df["p2key"] = df["p2key"].astype(str)
    
    # Convert raw encodings to sides
    server_side = to_side(df["server_raw"])
    winner_side = to_side(df["pt_winner_raw"])
    
    # Create boolean masks
    m1 = (server_side == 1).fillna(False).to_numpy()
    m2 = (server_side == 2).fillna(False).to_numpy()
    w1 = (winner_side == 1).fillna(False).to_numpy()
    w2 = (winner_side == 2).fillna(False).to_numpy()
    
    # Map to player keys
    df["server_key"] = np.where(m1, df["p1key"], np.where(m2, df["p2key"], np.nan))
    df["pt_winner_key"] = np.where(w1, df["p1key"], np.where(w2, df["p2key"], np.nan))
    
    # Drop unparseable rows
    before = len(df)
    df = df.dropna(subset=["server_key", "pt_winner_key"]).copy()
    after = len(df)
    
    if before > after:
        print(f"Dropped {before - after} points with unparseable server/winner ({(before-after)/before:.2%})")
    
    # Derive returner and server outcome
    df["returner_key"] = np.where(
        df["server_key"] == df["p1key"],
        df["p2key"],
        df["p1key"]
    )
    df["server_won_point"] = (df["pt_winner_key"] == df["server_key"]).astype(int)
    
    return df


def parse_score(points: pd.DataFrame) -> pd.DataFrame:
    """
    Parse P1Score and P2Score to numeric point counts within game.
    
    Adds columns:
    - p1_pt_in_game: P1's point count (0-4)
    - p2_pt_in_game: P2's point count (0-4)
    
    Parameters
    ----------
    points : pd.DataFrame
        Must have: P1Score, P2Score
        
    Returns
    -------
    pd.DataFrame
        Points with parsed score columns
    """
    df = points.copy()
    
    if "P1Score" not in df.columns or "P2Score" not in df.columns:
        print("Warning: P1Score/P2Score not found, skipping score parsing")
        return df
    
    df["p1_pt_in_game"] = df["P1Score"].map(score_to_pts)
    df["p2_pt_in_game"] = df["P2Score"].map(score_to_pts)
    
    na_rate = df["p1_pt_in_game"].isna().mean()
    if na_rate > 0.05:
        print(f"Warning: {na_rate:.1%} of scores couldn't be parsed")
    
    return df


def parse_server(points: pd.DataFrame) -> pd.DataFrame:
    """
    Convenience wrapper to parse both point winner and score.
    
    Parameters
    ----------
    points : pd.DataFrame
        Raw point data
        
    Returns
    -------
    pd.DataFrame
        Points with all parsed columns
    """
    df = parse_point_winner(points)
    df = parse_score(df)
    return df
