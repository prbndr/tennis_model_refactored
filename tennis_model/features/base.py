"""
Base feature engineering: player encodings and base probabilities.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from typing import Dict, Tuple


class PlayerEncoder:
    """
    Encode players as sparse features for logistic regression.
    
    Creates one-hot encodings for server and returner identities.
    """
    
    def __init__(self):
        self.player_index: Dict[str, int] = {}
        self.n_players: int = 0
        
    def fit(self, points: pd.DataFrame) -> "PlayerEncoder":
        """
        Learn player vocabulary from data.
        
        Parameters
        ----------
        points : pd.DataFrame
            Must have server_key and returner_key columns
            
        Returns
        -------
        self
        """
        players = pd.Index(
            pd.unique(pd.concat([points["server_key"], points["returner_key"]]))
        ).sort_values()
        
        self.player_index = {p: i for i, p in enumerate(players)}
        self.n_players = len(players)
        
        print(f"Encoded {self.n_players} unique players")
        
        return self
    
    def transform(self, points: pd.DataFrame) -> sparse.csr_matrix:
        """
        Transform points to sparse feature matrix.
        
        Parameters
        ----------
        points : pd.DataFrame
            Must have server_key and returner_key columns
            
        Returns
        -------
        scipy.sparse.csr_matrix
            Shape (n_points, 1 + 2*n_players)
            Columns: [intercept, server_1, ..., server_n, returner_1, ..., returner_n]
        """
        srv_idx = points["server_key"].map(self.player_index).to_numpy()
        ret_idx = points["returner_key"].map(self.player_index).to_numpy()
        
        N = len(points)
        
        # Check for unmapped players
        unknown_srv = pd.isna(srv_idx).sum()
        unknown_ret = pd.isna(ret_idx).sum()
        
        if unknown_srv > 0 or unknown_ret > 0:
            # Only warn if significant
            if unknown_srv > N * 0.01 or unknown_ret > N * 0.01:
                print(f"Warning: {unknown_srv} unknown servers ({unknown_srv/N:.1%}), "
                      f"{unknown_ret} unknown returners ({unknown_ret/N:.1%})")
                print("  Tip: ELO features will help with unknown players")
            
            # Map unknown players to index -1 (will be all zeros in sparse matrix)
            srv_idx = np.nan_to_num(srv_idx, nan=-1).astype(int)
            ret_idx = np.nan_to_num(ret_idx, nan=-1).astype(int)
        
        # Intercept
        X_intercept = sparse.csr_matrix(np.ones((N, 1)))
        
        # One-hot encode servers (skip unknown players with index -1)
        valid_srv = srv_idx >= 0
        X_srv = sparse.csr_matrix(
            (np.ones(valid_srv.sum()), (np.where(valid_srv)[0], srv_idx[valid_srv])),
            shape=(N, self.n_players)
        )
        
        # One-hot encode returners
        valid_ret = ret_idx >= 0
        X_ret = sparse.csr_matrix(
            (np.ones(valid_ret.sum()), (np.where(valid_ret)[0], ret_idx[valid_ret])),
            shape=(N, self.n_players)
        )
        
        # Stack: [intercept | server features | returner features]
        X = sparse.hstack([X_intercept, X_srv, X_ret], format="csr")
        
        return X
    
    def fit_transform(self, points: pd.DataFrame) -> sparse.csr_matrix:
        """Fit and transform in one step."""
        return self.fit(points).transform(points)
    
    def get_feature_names(self) -> list:
        """Get human-readable feature names."""
        players = sorted(self.player_index.keys(), key=lambda x: self.player_index[x])
        
        names = ["intercept"]
        names += [f"srv_{p}" for p in players]
        names += [f"ret_{p}" for p in players]
        
        return names


def add_base_probabilities(
    points: pd.DataFrame,
    point_probs: np.ndarray,
    player_index: Dict[str, int]
) -> pd.DataFrame:
    """
    Add base point-win probabilities to dataframe.
    
    Parameters
    ----------
    points : pd.DataFrame
        Point data with server_key, returner_key
    point_probs : np.ndarray
        Predicted probabilities from point model
    player_index : Dict[str, int]
        Mapping from player name to index
        
    Returns
    -------
    pd.DataFrame
        Points with p_pt_srv column added
    """
    df = points.copy()
    df["p_pt_srv"] = point_probs
    
    return df


def extract_player_parameters(
    coef: np.ndarray,
    intercept: float,
    player_index: Dict[str, int]
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Extract interpretable player serve/return parameters from model.
    
    Parameters
    ----------
    coef : np.ndarray
        Model coefficients (shape: 1 + 2*n_players)
    intercept : float
        Model intercept
    player_index : Dict[str, int]
        Player name to index mapping
        
    Returns
    -------
    serve_params : Dict[str, float]
        Serve strength for each player
    return_params : Dict[str, float]
        Return strength for each player
    """
    n_players = len(player_index)
    
    # Coefficients are: [intercept effects | serve effects | return effects]
    # But intercept is stored separately, so coef is just [serve | return]
    coef_flat = coef.ravel()
    
    # Skip first element (intercept), then split
    b_srv = coef_flat[1:1 + n_players]
    b_ret = coef_flat[1 + n_players:1 + 2*n_players]
    
    # Reverse the player_index to go from index to name
    idx_to_player = {i: p for p, i in player_index.items()}
    
    serve_params = {idx_to_player[i]: float(b_srv[i]) for i in range(n_players)}
    return_params = {idx_to_player[i]: float(b_ret[i]) for i in range(n_players)}
    
    return serve_params, return_params


def p_server_wins_point_lookup(
    serve_params: Dict[str, float],
    return_params: Dict[str, float],
    intercept: float
) -> callable:
    """
    Create a lookup function for point win probability.
    
    Parameters
    ----------
    serve_params : Dict[str, float]
        Server parameters
    return_params : Dict[str, float]
        Return parameters
    intercept : float
        Model intercept
        
    Returns
    -------
    callable
        Function(server_name, returner_name) -> probability
    """
    def lookup(server_name: str, returner_name: str) -> float:
        b_srv = serve_params.get(server_name)
        b_ret = return_params.get(returner_name)
        
        if b_srv is None or b_ret is None:
            return np.nan
        
        z = intercept + b_srv + b_ret
        return float(1.0 / (1.0 + np.exp(-z)))
    
    return lookup
