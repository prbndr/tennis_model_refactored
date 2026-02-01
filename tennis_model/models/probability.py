"""
Tennis probability calculations using dynamic programming.

Core functions for computing win probabilities at different levels:
- Point → Game
- Game → Set (with tiebreaks)
- Set → Match
"""

import numpy as np
from functools import lru_cache


def game_win_prob_from_points(p: float, a: int, b: int) -> float:
    """
    Exact probability server wins the current game given point-win prob p
    and within-game score (a,b).
    
    Parameters
    ----------
    p : float
        Probability server wins a single point (0.0 to 1.0)
    a : int
        Server's point count (0=0, 1=15, 2=30, 3=40, 4=AD)
    b : int
        Returner's point count (same encoding)
        
    Returns
    -------
    float
        Probability server wins the game from this state
        
    Notes
    -----
    Handles deuce/advantage states with closed-form solution.
    For pre-deuce states, uses small DP grid.
    
    Examples
    --------
    >>> game_win_prob_from_points(0.65, 0, 0)  # 0-0
    0.8296...
    >>> game_win_prob_from_points(0.65, 3, 3)  # deuce
    0.7752...
    """
    p = float(p)
    if not (0.0 <= p <= 1.0):
        return np.nan
    
    a = int(a)
    b = int(b)
    
    # Terminal states
    if a >= 4 and a - b >= 2:
        return 1.0
    if b >= 4 and b - a >= 2:
        return 0.0
    
    q = 1.0 - p
    
    # Deuce win probability (closed form)
    denom = (p * p + q * q)
    if denom == 0:
        p_deuce = 1.0 if p == 1.0 else 0.0
    else:
        p_deuce = p * p / denom
    
    # Advantage states
    if a == 4 and b == 3:  # server AD
        return p + q * p_deuce
    if a == 3 and b == 4:  # returner AD
        return p * p_deuce
    
    # Deuce-equivalent states (e.g., 5-5, 6-5, etc.)
    if a >= 3 and b >= 3:
        if a == b:
            return p_deuce
        if a == b + 1:
            return p + q * p_deuce
        if b == a + 1:
            return p * p_deuce
    
    # Pre-deuce states: use DP on small grid
    maxv = 4
    F = np.zeros((maxv + 3, maxv + 3), dtype=float)
    
    # Fill terminal states
    for x in range(maxv + 3):
        for y in range(maxv + 3):
            if x >= 4 and x - y >= 2:
                F[x, y] = 1.0
            elif y >= 4 and y - x >= 2:
                F[x, y] = 0.0
    
    # Deuce-ish states
    F[3, 3] = p_deuce
    F[4, 3] = p + q * p_deuce
    F[3, 4] = p * p_deuce
    F[4, 4] = p_deuce
    
    # Backward induction for pre-deuce region
    for x in range(3, -1, -1):
        for y in range(3, -1, -1):
            if (x, y) == (3, 3):
                continue
            F[x, y] = p * F[x + 1, y] + q * F[x, y + 1]
    
    # Return probability for requested state
    if 0 <= a <= 3 and 0 <= b <= 3:
        return float(F[a, b])
    
    # Fallback for unusual states
    if a >= b:
        if a == b:
            return p_deuce
        if a == b + 1:
            return p + q * p_deuce
    else:
        if b == a + 1:
            return p * p_deuce
    
    return np.nan


def tiebreak_win_prob_dp(pA: float, pB: float, first_server: int, cap: int = 30) -> float:
    """
    Approximate probability Player A wins a 7-point tiebreak (win by 2).
    
    Uses bounded DP with alternating service pattern.
    
    Parameters
    ----------
    pA : float
        P(A wins point on A's serve)
    pB : float
        P(B wins point on B's serve)
    first_server : int
        1 if A serves first in tiebreak, else 2
    cap : int, default=30
        Maximum points per side in DP grid (higher = more accurate)
        
    Returns
    -------
    float
        Probability A wins the tiebreak
        
    Notes
    -----
    Service pattern: first server gets 1 point, then alternates every 2 points.
    Cap of 30 is typically accurate to <0.001 for realistic probabilities.
    """
    pA = float(pA)
    pB = float(pB)
    
    def server_of(k: int) -> int:
        """Determine who serves the k-th point (0-indexed)."""
        if k == 0:
            return first_server
        block = (k - 1) // 2
        if block % 2 == 0:
            return 2 if first_server == 1 else 1
        else:
            return first_server
    
    # DP[a,b] = P(A wins from score a-b)
    DP = np.zeros((cap + 1, cap + 1), dtype=float)
    
    # Terminal conditions
    for a in range(cap + 1):
        for b in range(cap + 1):
            if a >= 7 and a - b >= 2:
                DP[a, b] = 1.0
            elif b >= 7 and b - a >= 2:
                DP[a, b] = 0.0
    
    # Backward fill
    for a in range(cap, -1, -1):
        for b in range(cap, -1, -1):
            if (a >= 7 and a - b >= 2) or (b >= 7 and b - a >= 2):
                continue
            
            k = a + b
            srv = server_of(k)
            
            if srv == 1:
                p = pA  # A serves, so A wins point with prob pA
            else:
                p = 1.0 - pB  # B serves, so A wins point with prob (1 - pB)
            
            # Handle edge case at boundary
            a_next = min(a + 1, cap)
            b_next = min(b + 1, cap)
            
            DP[a, b] = p * DP[a_next, b] + (1 - p) * DP[a, b_next]
    
    return float(DP[0, 0])


def set_win_prob_dp(
    gA: int,
    gB: int,
    next_server: int,
    pA: float,
    pB: float,
    tb_cap: int = 30
) -> float:
    """
    Exact set win probability for Player A from current game score.
    
    Parameters
    ----------
    gA : int
        Games won by A (0-6)
    gB : int
        Games won by B (0-6)
    next_server : int
        1 if A serves next game, else 2
    pA : float
        P(A wins point on A's serve)
    pB : float
        P(B wins point on B's serve)
    tb_cap : int, default=30
        Tiebreak DP grid size
        
    Returns
    -------
    float
        Probability A wins the set
        
    Notes
    -----
    - Uses game hold probabilities derived from point probabilities
    - Handles 6-6 tiebreak correctly
    - No recursion, pure DP
    """
    gA = int(gA)
    gB = int(gB)
    next_server = int(next_server)
    pA = float(pA)
    pB = float(pB)
    
    # Convert point win probs to game hold probs (from 0-0 start)
    holdA = game_win_prob_from_points(pA, 0, 0)
    holdB = game_win_prob_from_points(pB, 0, 0)
    
    # State space: games for A, games for B, next server
    # DP[a, b, s] = P(A wins set from games a-b with server s)
    DP = np.zeros((8, 8, 3), dtype=float)  # use indices 1 and 2 for server
    
    # Terminal states
    for a in range(8):
        for b in range(8):
            for s in (1, 2):
                if a >= 6 and a - b >= 2:
                    DP[a, b, s] = 1.0
                elif b >= 6 and b - a >= 2:
                    DP[a, b, s] = 0.0
                elif a == 6 and b == 6:
                    DP[a, b, s] = tiebreak_win_prob_dp(pA, pB, s, cap=tb_cap)
    
    # Backward fill
    for a in range(7, -1, -1):
        for b in range(7, -1, -1):
            if (a >= 6 and a - b >= 2) or (b >= 6 and b - a >= 2) or (a == 6 and b == 6):
                continue
            
            for s in (1, 2):
                if s == 1:
                    pg = holdA  # A serves, prob A wins game
                else:
                    pg = 1.0 - holdB  # B serves, prob A wins game
                
                s_next = 2 if s == 1 else 1
                
                a1 = min(a + 1, 7)
                b1 = min(b + 1, 7)
                
                DP[a, b, s] = pg * DP[a1, b, s_next] + (1 - pg) * DP[a, b1, s_next]
    
    # Clamp inputs
    gA = max(0, min(gA, 7))
    gB = max(0, min(gB, 7))
    next_server = 1 if next_server == 1 else 2
    
    return float(DP[gA, gB, next_server])


def match_win_prob(setsA: int, setsB: int, best_of: int, set_p: float) -> float:
    """
    Probability A wins match given current sets won and future set probability.
    
    Parameters
    ----------
    setsA : int
        Sets won by A so far
    setsB : int
        Sets won by B so far
    best_of : int
        3 or 5 (best-of format)
    set_p : float
        P(A wins a fresh set from 0-0)
        
    Returns
    -------
    float
        Probability A wins the match
        
    Notes
    -----
    Assumes future sets are i.i.d. with probability set_p.
    Uses memoization for efficiency.
    """
    need = best_of // 2 + 1
    
    @lru_cache(maxsize=None)
    def f(a: int, b: int) -> float:
        if a >= need:
            return 1.0
        if b >= need:
            return 0.0
        return set_p * f(a + 1, b) + (1 - set_p) * f(a, b + 1)
    
    return float(f(int(setsA), int(setsB)))
