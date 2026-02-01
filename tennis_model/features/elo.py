"""
ELO rating system for tennis prediction.

Despite limitations for ranking (Reddit discussions about volatility, etc.),
ELO is useful as a FEATURE for prediction models because it:
1. Provides a continuous skill measure
2. Transfers knowledge to unknown players via their opponents
3. Adapts to recent form
4. Has surface-specific variants

References:
- FiveThirtyEight Tennis ELO: https://fivethirtyeight.com/features/serena-williams-and-the-difference-between-all-time-great-and-greatest-of-all-time/
- Tennis Abstract ELO: http://www.tennisabstract.com/blog/category/elo-ratings/
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
from collections import defaultdict


class TennisELO:
    """
    ELO rating system for tennis with surface-specific ratings.
    
    Parameters
    ----------
    k_factor : float
        How much ratings change per match (typical: 20-40)
    initial_rating : float
        Starting rating for new players (typical: 1500)
    surface_weight : float
        How much to weight surface-specific vs. overall rating (0-1)
    
    Attributes
    ----------
    ratings : Dict[str, float]
        Overall ratings by player
    surface_ratings : Dict[str, Dict[str, float]]
        Surface-specific ratings {player: {surface: rating}}
    """
    
    def __init__(
        self,
        k_factor: float = 32,
        initial_rating: float = 1500,
        surface_weight: float = 0.3,
    ):
        self.k = k_factor
        self.initial_rating = initial_rating
        self.surface_weight = surface_weight
        
        # Overall ratings
        self.ratings: Dict[str, float] = defaultdict(lambda: initial_rating)
        
        # Surface-specific ratings: {surface: {player: rating}}
        self.surface_ratings: Dict[str, Dict[str, float]] = defaultdict(
            lambda: defaultdict(lambda: initial_rating)
        )
        
        # Track number of matches for uncertainty
        self.match_count: Dict[str, int] = defaultdict(int)
        
    def expected_score(self, rating_a: float, rating_b: float) -> float:
        """
        Compute expected score for player A.
        
        Parameters
        ----------
        rating_a : float
            Rating of player A
        rating_b : float
            Rating of player B
            
        Returns
        -------
        float
            Expected score for A (0 to 1)
        """
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400))
    
    def get_rating(
        self,
        player: str,
        surface: Optional[str] = None,
        blend: bool = True
    ) -> float:
        """
        Get player's rating (optionally blended with surface rating).
        
        Parameters
        ----------
        player : str
            Player name
        surface : str, optional
            Surface type (e.g., 'clay', 'grass', 'hard')
        blend : bool
            Whether to blend overall + surface ratings
            
        Returns
        -------
        float
            Player's rating
        """
        overall = self.ratings[player]
        
        if surface is None or not blend:
            return overall
        
        surface_rating = self.surface_ratings[surface][player]
        
        # Blend: overall (70%) + surface-specific (30%)
        return (1 - self.surface_weight) * overall + self.surface_weight * surface_rating
    
    def update_ratings(
        self,
        winner: str,
        loser: str,
        surface: Optional[str] = None,
        winner_score: int = 1,
        loser_score: int = 0,
    ):
        """
        Update ratings after a match.
        
        Parameters
        ----------
        winner : str
            Winner's name
        loser : str
            Loser's name
        surface : str, optional
            Surface type
        winner_score : int
            Sets won by winner (for weighted updates)
        loser_score : int
            Sets won by loser
        """
        # Get current ratings
        r_winner = self.get_rating(winner, surface, blend=False)
        r_loser = self.get_rating(loser, surface, blend=False)
        
        # Expected scores
        exp_winner = self.expected_score(r_winner, r_loser)
        
        # Actual result (1 = winner won, 0 = winner lost)
        actual = 1.0
        
        # Update amount (consider match closeness)
        match_weight = 1.0
        if winner_score is not None and loser_score is not None:
            # Closer matches = smaller updates
            total_sets = winner_score + loser_score
            match_weight = 1.0 + 0.2 * (loser_score / total_sets) if total_sets > 0 else 1.0
        
        k = self.k * match_weight
        
        # Update overall ratings
        self.ratings[winner] += k * (actual - exp_winner)
        self.ratings[loser] += k * ((1 - actual) - (1 - exp_winner))
        
        # Update surface ratings
        if surface:
            r_winner_surf = self.surface_ratings[surface][winner]
            r_loser_surf = self.surface_ratings[surface][loser]
            
            exp_winner_surf = self.expected_score(r_winner_surf, r_loser_surf)
            
            self.surface_ratings[surface][winner] += k * (actual - exp_winner_surf)
            self.surface_ratings[surface][loser] += k * ((1 - actual) - (1 - exp_winner_surf))
        
        # Update match counts
        self.match_count[winner] += 1
        self.match_count[loser] += 1
    
    def get_rating_diff(
        self,
        player_a: str,
        player_b: str,
        surface: Optional[str] = None
    ) -> float:
        """
        Get rating difference between two players.
        
        Parameters
        ----------
        player_a : str
            First player
        player_b : str
            Second player
        surface : str, optional
            Surface for surface-adjusted ratings
            
        Returns
        -------
        float
            Rating difference (positive = A is stronger)
        """
        return self.get_rating(player_a, surface) - self.get_rating(player_b, surface)
    
    def get_match_probability(
        self,
        player_a: str,
        player_b: str,
        surface: Optional[str] = None
    ) -> float:
        """
        Get probability that player A beats player B.
        
        Parameters
        ----------
        player_a : str
            First player
        player_b : str
            Second player
        surface : str, optional
            Surface
            
        Returns
        -------
        float
            P(A beats B)
        """
        r_a = self.get_rating(player_a, surface)
        r_b = self.get_rating(player_b, surface)
        return self.expected_score(r_a, r_b)


def infer_match_winners(matches: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """
    Infer match winners from point-by-point data when not available in matches.
    
    The winner is the player who won the last point of the match.
    
    Parameters
    ----------
    matches : pd.DataFrame
        Match metadata (may have missing winners)
    points : pd.DataFrame
        Point-by-point data with pt_winner_key
        
    Returns
    -------
    pd.DataFrame
        Matches with inferred winners filled in
    """
    # Find last point of each match
    last_points = (
        points.sort_values(['match_id', 'set_no', 'game_no', 'pt_no'])
        .groupby('match_id')
        .tail(1)
        [['match_id', 'pt_winner_key', 'p1key', 'p2key']]
    )
    
    # Determine winner as 1 or 2
    last_points['inferred_winner'] = np.where(
        last_points['pt_winner_key'] == last_points['p1key'],
        1.0,
        np.where(
            last_points['pt_winner_key'] == last_points['p2key'],
            2.0,
            np.nan
        )
    )
    
    # Merge back to matches
    matches_with_inferred = matches.merge(
        last_points[['match_id', 'inferred_winner']],
        on='match_id',
        how='left'
    )
    
    # Fill missing winners with inferred
    matches_with_inferred['winner'] = matches_with_inferred['winner'].fillna(
        matches_with_inferred['inferred_winner']
    )
    
    matches_with_inferred = matches_with_inferred.drop(columns=['inferred_winner'])
    
    return matches_with_inferred


def build_elo_ratings(
    matches: pd.DataFrame,
    points: pd.DataFrame = None,
    k_factor: float = 32,
    surface_weight: float = 0.3,
    surface_map: Optional[Dict[str, str]] = None,
) -> TennisELO:
    """
    Build ELO ratings from historical match data.
    
    Parameters
    ----------
    matches : pd.DataFrame
        Match results with columns: player1, player2, winner, slam, year
    points : pd.DataFrame, optional
        Point data to infer winners if missing from matches
    k_factor : float
        ELO K-factor
    surface_weight : float
        Weight for surface-specific ratings
    surface_map : Dict[str, str], optional
        Mapping from slam to surface
        
    Returns
    -------
    TennisELO
        Fitted ELO system
    """
    if surface_map is None:
        surface_map = {
            'ausopen': 'hard',
            'frenchopen': 'clay',
            'wimbledon': 'grass',
            'usopen': 'hard',
        }
    
    # Infer winners from point data if needed
    winner_na_rate = matches['winner'].isna().mean()
    if winner_na_rate > 0.5 and points is not None:
        print(f"  Winner data missing for {winner_na_rate:.1%} of matches - inferring from point data...")
        matches = infer_match_winners(matches, points)
        print(f"  After inference: {matches['winner'].isna().mean():.1%} still missing")
    else:
        print(f"  Winner NA rate: {winner_na_rate:.1%}")
    
    elo = TennisELO(k_factor=k_factor, surface_weight=surface_weight)
    
    # Sort by year and slam if tourney_date not available
    if 'tourney_date' in matches.columns:
        matches_sorted = matches.sort_values('tourney_date').copy()
    elif 'year' in matches.columns and 'slam' in matches.columns:
        # Create a sorting key: year first, then slam order
        slam_order = {'ausopen': 1, 'frenchopen': 2, 'wimbledon': 3, 'usopen': 4}
        matches_sorted = matches.copy()
        matches_sorted['_slam_order'] = matches_sorted['slam'].map(slam_order).fillna(5)
        matches_sorted = matches_sorted.sort_values(['year', '_slam_order'])
    else:
        # No time info, just use as-is
        matches_sorted = matches.copy()
    
    n_matches = len(matches_sorted)
    n_processed = 0
    n_valid = 0
    
    for _, match in matches_sorted.iterrows():
        n_processed += 1
        
        p1 = match.get('player1')
        p2 = match.get('player2')
        winner_num = match.get('winner')
        slam = match.get('slam')
        
        if pd.isna(p1) or pd.isna(p2):
            continue
        
        # Determine winner/loser
        winner = None
        loser = None
        
        if pd.isna(winner_num):
            continue
        
        # Case 1: winner is 1 or 2
        if winner_num == 1 or winner_num == 1.0 or str(winner_num) == '1' or str(winner_num) == '1.0':
            winner, loser = p1, p2
        elif winner_num == 2 or winner_num == 2.0 or str(winner_num) == '2' or str(winner_num) == '2.0':
            winner, loser = p2, p1
        # Case 2: winner is player name
        elif str(winner_num) == str(p1):
            winner, loser = p1, p2
        elif str(winner_num) == str(p2):
            winner, loser = p2, p1
        
        if winner is None or loser is None:
            continue
        
        n_valid += 1
        
        # Get surface
        surface = surface_map.get(slam) if slam else None
        
        # Update ratings
        elo.update_ratings(winner, loser, surface)
    
    print(f"  Processed {n_processed} matches, {n_valid} valid for ELO")
    
    return elo


def add_elo_features(
    points: pd.DataFrame,
    matches: pd.DataFrame,
    k_factor: float = 32,
    surface_weight: float = 0.3,
) -> pd.DataFrame:
    """
    Add ELO rating features to point-level data.
    
    Features added:
    - srv_elo: Server's overall ELO
    - ret_elo: Returner's overall ELO
    - elo_diff: Server ELO - Returner ELO
    - srv_elo_surface: Server's surface-adjusted ELO
    - ret_elo_surface: Returner's surface-adjusted ELO
    - elo_diff_surface: Surface-adjusted difference
    
    Parameters
    ----------
    points : pd.DataFrame
        Point-level data
    matches : pd.DataFrame
        Match results (for building ratings)
    k_factor : float
        ELO K-factor
    surface_weight : float
        Surface weighting
        
    Returns
    -------
    pd.DataFrame
        Points with ELO features
    """
    print("Building ELO ratings from historical matches...")
    
    # Build ELO system (pass points for winner inference)
    elo = build_elo_ratings(matches, points, k_factor, surface_weight)
    
    print(f"  Rated {len(elo.ratings)} players")
    
    # Surface mapping
    surface_map = {
        'ausopen': 'hard',
        'frenchopen': 'clay',
        'wimbledon': 'grass',
        'usopen': 'hard',
    }
    
    df = points.copy()
    
    # Map slam to surface
    df['surface'] = df['slam'].map(surface_map)
    
    # Add ELO features
    df['srv_elo'] = df['server_key'].map(lambda x: elo.get_rating(x, blend=False))
    df['ret_elo'] = df['returner_key'].map(lambda x: elo.get_rating(x, blend=False))
    df['elo_diff'] = df['srv_elo'] - df['ret_elo']
    
    # Surface-adjusted ELO
    df['srv_elo_surface'] = df.apply(
        lambda row: elo.get_rating(row['server_key'], row['surface'], blend=True),
        axis=1
    )
    df['ret_elo_surface'] = df.apply(
        lambda row: elo.get_rating(row['returner_key'], row['surface'], blend=True),
        axis=1
    )
    df['elo_diff_surface'] = df['srv_elo_surface'] - df['ret_elo_surface']
    
    # Normalize ELO differences for model stability
    elo_mean = df['elo_diff'].mean()
    elo_std = df['elo_diff'].std()
    df['elo_diff_norm'] = (df['elo_diff'] - elo_mean) / elo_std
    df['elo_diff_surface_norm'] = (df['elo_diff_surface'] - elo_mean) / elo_std
    
    print(f"  ELO difference range: {df['elo_diff'].min():.0f} to {df['elo_diff'].max():.0f}")
    print(f"  Mean ELO difference: {elo_mean:.1f} ± {elo_std:.1f}")
    
    return df
