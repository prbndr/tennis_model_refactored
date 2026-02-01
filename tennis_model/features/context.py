"""
Contextual features based on match situation.

These features capture the importance and pressure of different points.
"""

import numpy as np
import pandas as pd


def add_context_features(points: pd.DataFrame) -> pd.DataFrame:
    """
    Add situational context features.
    
    Features added:
    - is_breakpoint: Whether current point is a break point
    - is_set_point: Whether current point is a set point
    - is_match_point: Whether current point is a match point
    - game_deficit: How many games behind the server is
    - must_hold: Whether server must hold to stay alive
    - serving_for_set: Whether server is serving for the set
    - total_games_in_set: Total games played so far in set
    - high_pressure: Whether this is any high-stakes point
    
    Parameters
    ----------
    points : pd.DataFrame
        Must have game score context (_gA, _gB) and point scores
        
    Returns
    -------
    pd.DataFrame
        Points with context features
    """
    df = points.copy()
    
    # Ensure we have game score context
    if "_gA" not in df.columns or "_gB" not in df.columns:
        print("Warning: _gA/_gB not found, attempting to reconstruct...")
        df = _reconstruct_game_score(df)
    
    # Break point detection - use actual flags from data if available
    if "P1BreakPoint" in df.columns and "P2BreakPoint" in df.columns:
        print("  Using P1BreakPoint/P2BreakPoint from data")
        # BP when server is P1 and P2 has break point, or vice versa
        df["is_breakpoint"] = (
            ((df["server_key"] == df["p1key"]) & (df["P2BreakPoint"] == 1)) |
            ((df["server_key"] == df["p2key"]) & (df["P1BreakPoint"] == 1))
        ).astype(int)
    else:
        print("  Inferring break points from score")
        df["is_breakpoint"] = _is_breakpoint(df)
    
    # Set point detection
    df["is_set_point"] = _is_set_point(df)
    
    # Match point detection (requires sets tracking)
    if "sets_won_p1" in df.columns and "sets_won_p2" in df.columns:
        df["is_match_point"] = _is_match_point(df)
    else:
        df["is_match_point"] = 0
    
    # Score deficits
    df["game_deficit"] = df["_gB"] - df["_gA"]
    
    if "sets_won_p1" in df.columns and "sets_won_p2" in df.columns:
        # Deficit from server's perspective
        df["set_deficit"] = np.where(
            df["server_key"] == df["p1key"],
            df["sets_won_p2"] - df["sets_won_p1"],
            df["sets_won_p1"] - df["sets_won_p2"]
        )
    else:
        df["set_deficit"] = 0
    
    # Must-hold situations (down a break or facing set/match point)
    df["must_hold"] = (
        ((df["game_deficit"] == -1) & (df["_gA"] >= 4)) |
        (df["is_set_point"] & (df["set_deficit"] >= 0))
    ).astype(int)
    
    # Serving for set
    df["serving_for_set"] = (
        ((df["_gA"] == 5) & (df["_gB"] <= 4)) |
        ((df["_gA"] == 6) & (df["_gB"] == 5))
    ).astype(int)
    
    # Game phase
    df["total_games_in_set"] = df["_gA"] + df["_gB"]
    df["is_early_set"] = (df["total_games_in_set"] <= 4).astype(int)
    df["is_late_set"] = (df["total_games_in_set"] >= 10).astype(int)
    
    # Overall pressure indicator
    df["high_pressure"] = (
        df["is_breakpoint"] |
        df["is_set_point"] |
        df["is_match_point"] |
        (df["total_games_in_set"] >= 10)
    ).astype(int)
    
    return df


def _is_breakpoint(df: pd.DataFrame) -> pd.Series:
    """
    Detect break points (returner can win game on this point).
    
    CRITICAL: We need the score BEFORE this point is played.
    The P1Score/P2Score in the data is AFTER the point.
    So we need to look at the PREVIOUS row's score, or reconstruct.
    
    Actually, checking the data: P1Score/P2Score appears to be the score
    GOING INTO the point (before it's played). Let me verify the logic:
    
    Break point = returner at game point:
    - 0-40, 15-40, 30-40 (returner winning 40-X where X < 40)
    - 40-AD (returner has advantage)
    """
    if "p1_pt_in_game" not in df.columns or "p2_pt_in_game" not in df.columns:
        return pd.Series(0, index=df.index)
    
    # When P1 serves (P2 is returner), it's a BP if:
    # - P2 at 40 (3) and P1 at 0/15/30 (0/1/2), OR
    # - P2 has AD (4) and P1 at 40 (3)
    bp_p1_serves = (
        (df["server_key"] == df["p1key"]) &
        (
            # P2 (returner) at 40, P1 (server) below 40
            ((df["p2_pt_in_game"] == 3) & (df["p1_pt_in_game"] <= 2)) |
            # P2 (returner) has advantage
            ((df["p2_pt_in_game"] == 4) & (df["p1_pt_in_game"] == 3))
        )
    )
    
    # When P2 serves (P1 is returner), it's a BP if:
    # - P1 at 40 (3) and P2 at 0/15/30 (0/1/2), OR  
    # - P1 has AD (4) and P2 at 40 (3)
    bp_p2_serves = (
        (df["server_key"] == df["p2key"]) &
        (
            # P1 (returner) at 40, P2 (server) below 40
            ((df["p1_pt_in_game"] == 3) & (df["p2_pt_in_game"] <= 2)) |
            # P1 (returner) has advantage
            ((df["p1_pt_in_game"] == 4) & (df["p2_pt_in_game"] == 3))
        )
    )
    
    return (bp_p1_serves | bp_p2_serves).astype(int)


def _is_set_point(df: pd.DataFrame) -> pd.Series:
    """
    Detect set points (player can win set on this point).
    """
    if "_gA" not in df.columns:
        return pd.Series(0, index=df.index)
    
    # P1 set point: P1 has 5+ games, ahead by 1+, and P1 is one point from winning game
    p1_set_point = (
        (df["_gA"] >= 5) &
        (df["_gA"] - df["_gB"] >= 1) &
        (df["p1_pt_in_game"] >= 3) if "p1_pt_in_game" in df.columns else False
    )
    
    # P2 set point
    p2_set_point = (
        (df["_gB"] >= 5) &
        (df["_gB"] - df["_gA"] >= 1) &
        (df["p2_pt_in_game"] >= 3) if "p2_pt_in_game" in df.columns else False
    )
    
    return (p1_set_point | p2_set_point).astype(int)


def _is_match_point(df: pd.DataFrame) -> pd.Series:
    """
    Detect match points (player can win match on this point).
    """
    if "sets_won_p1" not in df.columns:
        return pd.Series(0, index=df.index)
    
    # Determine sets needed to win
    best_of = df.get("best_of", 3).fillna(3).astype(int)
    sets_needed = (best_of // 2) + 1
    
    # P1 match point: P1 one set away from winning AND it's a set point for P1
    p1_match_point = (
        (df["sets_won_p1"] >= sets_needed - 1) &
        (_is_set_point(df) == 1) &
        (df["p1_pt_in_game"] >= 3) if "p1_pt_in_game" in df.columns else False
    )
    
    # P2 match point
    p2_match_point = (
        (df["sets_won_p2"] >= sets_needed - 1) &
        (_is_set_point(df) == 1) &
        (df["p2_pt_in_game"] >= 3) if "p2_pt_in_game" in df.columns else False
    )
    
    return (p1_match_point | p2_match_point).astype(int)


def _reconstruct_game_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reconstruct games won from point data if not present.
    
    Uses P1GamesWon and P2GamesWon if available, otherwise attempts to infer.
    """
    if "P1GamesWon" in df.columns and "P2GamesWon" in df.columns:
        df["_gA"] = pd.to_numeric(df["P1GamesWon"], errors="coerce").fillna(0).astype(int)
        df["_gB"] = pd.to_numeric(df["P2GamesWon"], errors="coerce").fillna(0).astype(int)
        print("  Using P1GamesWon/P2GamesWon from data")
    else:
        # Fallback: try to infer from game numbers and winners
        # This is approximate and may not be accurate
        if "GameWinner" in df.columns:
            # Count games won by each player up to this point in the set
            df["_gA"] = (
                df.groupby(["match_id", "set_no"])["GameWinner"]
                .transform(lambda x: (x.shift(1) == 1).cumsum())
                .fillna(0).astype(int)
            )
            df["_gB"] = (
                df.groupby(["match_id", "set_no"])["GameWinner"]
                .transform(lambda x: (x.shift(1) == 2).cumsum())
                .fillna(0).astype(int)
            )
            print("  Reconstructed game scores from GameWinner (approximate)")
        else:
            df["_gA"] = 0
            df["_gB"] = 0
            print("  WARNING: Could not reconstruct game scores - context features may be inaccurate")
    
    # Determine next server (simplified: alternates each game)
    if "server_raw" in df.columns:
        # First server of set
        first_server = df.groupby(["match_id", "set_no"])["server_raw"].transform("first")
        total_games = df["_gA"] + df["_gB"]
        
        # Alternates: if total_games is even, same as first, else opposite
        first_server_numeric = pd.to_numeric(first_server, errors="coerce")
        df["_ns"] = np.where(
            total_games % 2 == 0,
            first_server_numeric,
            3 - first_server_numeric  # Flip 1->2, 2->1
        )
        # Fill NaN with 1 (default)
        df["_ns"] = pd.Series(df["_ns"], index=df.index).fillna(1).astype(int)
    else:
        df["_ns"] = 1
    
    return df


def add_momentum_pressure_interaction(points: pd.DataFrame) -> pd.DataFrame:
    """
    Add interaction features between momentum and pressure.
    
    Theory: Momentum matters more in high-pressure situations.
    
    Parameters
    ----------
    points : pd.DataFrame
        Must have momentum features and context features
        
    Returns
    -------
    pd.DataFrame
        Points with interaction features
    """
    df = points.copy()
    
    # Check for required features
    if "srv_win_rate_L10" in df.columns and "high_pressure" in df.columns:
        df["momentum_x_pressure"] = df["srv_win_rate_L10"] * df["high_pressure"]
    
    if "srv_streak" in df.columns and "is_breakpoint" in df.columns:
        df["streak_on_bp"] = df["srv_streak"] * df["is_breakpoint"]
    
    return df
