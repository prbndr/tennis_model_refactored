"""
Momentum and recent form features.

These capture within-match dynamics that aren't visible from player identity alone.
"""

import numpy as np
import pandas as pd
from typing import List


def add_momentum_features(
    points: pd.DataFrame,
    windows: List[int] = [5, 10, 20]
) -> pd.DataFrame:
    """
    Add rolling momentum features to capture recent performance.
    
    Features added:
    - srv_win_rate_L{W}: Server's win rate in last W points served
    - ret_win_rate_L{W}: Returner's win rate in last W points returned  
    - bp_conversion_L{W}: Returner's break point conversion rate in last W BPs
    - srv_streak: Current consecutive points won by server
    - momentum_shift: Difference in recent win rates
    
    Parameters
    ----------
    points : pd.DataFrame
        Must be sorted by match_id, set_no, game_no, pt_no
        Must have: match_id, server_key, returner_key, server_won_point
    windows : List[int]
        Rolling window sizes to compute
        
    Returns
    -------
    pd.DataFrame
        Points with momentum features added
    """
    df = points.copy()
    
    # Ensure sorted
    df = df.sort_values(
        ["match_id", "set_no", "game_no", "pt_no"],
        kind="mergesort"
    )
    
    # Server and returner win indicators
    df["returner_won_point"] = 1 - df["server_won_point"]
    
    for window in windows:
        # Server's recent performance when serving
        # CRITICAL: shift(1) to only use PAST points, not current point
        df[f"srv_win_rate_L{window}"] = (
            df.groupby(["match_id", "server_key"])["server_won_point"]
            .transform(lambda x: x.rolling(window, min_periods=1).mean().shift(1))
        )
        
        # Returner's recent performance when returning
        # CRITICAL: shift(1) to only use PAST points, not current point
        df[f"ret_win_rate_L{window}"] = (
            df.groupby(["match_id", "returner_key"])["returner_won_point"]
            .transform(lambda x: x.rolling(window, min_periods=1).mean().shift(1))
        )
        
        # Momentum shift (difference in recent form)
        df[f"momentum_shift_L{window}"] = (
            df[f"srv_win_rate_L{window}"] - df[f"ret_win_rate_L{window}"]
        )
    
    # Break point conversion rate (if available)
    if "is_breakpoint" in df.columns:
        for window in windows:
            bp_mask = df["is_breakpoint"] == 1
            
            # Of returner's recent break points, what % did they convert?
            # CRITICAL: shift(1) to only use PAST break points
            df.loc[bp_mask, f"bp_conversion_L{window}"] = (
                df.loc[bp_mask]
                .groupby(["match_id", "returner_key"])["returner_won_point"]
                .transform(lambda x: x.rolling(window, min_periods=1).mean().shift(1))
            )
    
    # Current winning streak
    # CRITICAL: shift(1) so we only know streak BEFORE this point
    df["srv_streak"] = (
        df.groupby(["match_id", "server_key"])["server_won_point"]
        .transform(_compute_streak)
        .shift(1)
        .fillna(0)
    )
    
    df["ret_streak"] = (
        df.groupby(["match_id", "returner_key"])["returner_won_point"]
        .transform(_compute_streak)
        .shift(1)
        .fillna(0)
    )
    
    return df


def _compute_streak(series: pd.Series) -> pd.Series:
    """
    Compute current winning streak (positive) or losing streak (negative).
    
    Parameters
    ----------
    series : pd.Series
        Binary series of wins (1) and losses (0)
        
    Returns
    -------
    pd.Series
        Streak count (positive for wins, negative for losses)
    """
    # Group consecutive same values
    groups = (series != series.shift()).cumsum()
    
    # Count within each group
    streak = series.groupby(groups).cumcount() + 1
    
    # Make negative for losing streaks
    streak = np.where(series == 1, streak, -streak)
    
    return pd.Series(streak, index=series.index)


def add_fatigue_features(points: pd.DataFrame) -> pd.DataFrame:
    """
    Add features that proxy for physical fatigue.
    
    Features added:
    - total_points_played: Cumulative points in match
    - avg_rally_L10: Average rally length in last 10 points (if available)
    - time_since_last_game_won: Minutes since player last won a game (if available)
    
    Parameters
    ----------
    points : pd.DataFrame
        Point data
        
    Returns
    -------
    pd.DataFrame
        Points with fatigue features
    """
    df = points.copy()
    
    # Total points played (simple fatigue proxy)
    df["total_points_played"] = df.groupby("match_id").cumcount()
    
    # Average rally length (if RallyCount exists)
    if "RallyCount" in df.columns:
        df["avg_rally_L10"] = (
            df.groupby("match_id")["RallyCount"]
            .transform(lambda x: x.rolling(10, min_periods=1).mean())
        )
    
    # Time-based fatigue (if ElapsedTime exists)
    if "ElapsedTime" in df.columns:
        # Convert to minutes if it's a timedelta or time string
        try:
            df["elapsed_minutes"] = pd.to_timedelta(df["ElapsedTime"]).dt.total_seconds() / 60
            
            # Time since each player last won a game
            df["game_won_p1"] = (df["GameWinner"] == 1).astype(int)
            df["game_won_p2"] = (df["GameWinner"] == 2).astype(int)
            
            # (Implementation would track last game won timestamp)
            # Simplified version:
            df["points_since_last_game_p1"] = (
                df.groupby("match_id")["game_won_p1"]
                .transform(lambda x: x[::-1].cumsum()[::-1])
            )
        except:
            pass
    
    return df


def add_recent_performance_aggregates(
    points: pd.DataFrame,
    agg_cols: List[str] = None,
    window: int = 10
) -> pd.DataFrame:
    """
    Add aggregate statistics over recent points.
    
    Parameters
    ----------
    points : pd.DataFrame
        Point data
    agg_cols : List[str], optional
        Columns to aggregate (e.g., ['Speed_MPH', 'Rally'])
    window : int
        Rolling window size
        
    Returns
    -------
    pd.DataFrame
        Points with aggregated features
    """
    df = points.copy()
    
    if agg_cols is None:
        # Auto-detect numeric columns that might be useful
        agg_cols = []
        for col in df.columns:
            if col in ["Speed_MPH", "RallyCount", "Rally", "ServeWidth", "ServeDepth"]:
                if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                    agg_cols.append(col)
    
    for col in agg_cols:
        # Rolling mean
        df[f"{col}_mean_L{window}"] = (
            df.groupby("match_id")[col]
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
        )
        
        # Rolling std (volatility)
        df[f"{col}_std_L{window}"] = (
            df.groupby("match_id")[col]
            .transform(lambda x: x.rolling(window, min_periods=1).std())
        )
    
    return df
