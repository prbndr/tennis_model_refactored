"""
Point prediction model with feature engineering pipeline.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from typing import Dict, Optional, Tuple

from ..features.base import PlayerEncoder, extract_player_parameters, p_server_wins_point_lookup
from ..models.probability import game_win_prob_from_points, set_win_prob_dp, match_win_prob
from sklearn.preprocessing import StandardScaler


class PointPredictionModel:
    """
    End-to-end point prediction model.
    
    Combines:
    - Player encoding (sparse features)
    - Momentum features (optional)
    - Context features (optional)
    - Logistic regression
    """
    
    def __init__(
        self,
        use_momentum: bool = True,
        use_context: bool = True,
        use_elo: bool = True,
        solver: str = "lbfgs",
        C: float = 1.0,
        max_iter: int = 1000,
    ):
        """
        Parameters
        ----------
        use_momentum : bool
            Whether to include momentum features
        use_context : bool
            Whether to include context features
        use_elo : bool
            Whether to include ELO rating features
        solver : str
            sklearn solver
        C : float
            Regularization strength
        max_iter : int
            Maximum iterations (increased default for better convergence)
        """
        self.use_momentum = use_momentum
        self.use_context = use_context
        self.use_elo = use_elo
        
        self.encoder = PlayerEncoder()
        self.clf = LogisticRegression(
            solver=solver,
            C=C,
            max_iter=max_iter,
        )
        
        self.momentum_features = []
        self.context_features = []
        self.elo_features = []
        self.serve_params = {}
        self.return_params = {}
        self.intercept = 0.0
        
        # Scaler for continuous features
        self.scaler = StandardScaler() if (use_momentum or use_context or use_elo) else None
        self.continuous_features = []
        
    def fit(self, points: pd.DataFrame, y: Optional[np.ndarray] = None) -> "PointPredictionModel":
        """
        Fit the model.
        
        Parameters
        ----------
        points : pd.DataFrame
            Training points with all required features
        y : np.ndarray, optional
            Target labels (server_won_point). If None, extracted from points.
            
        Returns
        -------
        self
        """
        if y is None:
            if "server_won_point" not in points.columns:
                raise ValueError("Must provide y or have server_won_point column")
            y = points["server_won_point"].to_numpy().astype(int)
        
        # Build feature matrix
        X = self._build_features(points, fit=True)
        
        # Fit model
        self.clf.fit(X, y)
        
        # Extract player parameters for interpretability
        self.serve_params, self.return_params = extract_player_parameters(
            self.clf.coef_,
            self.clf.intercept_[0],
            self.encoder.player_index
        )
        self.intercept = float(self.clf.intercept_[0])
        
        return self
    
    def predict_proba(self, points: pd.DataFrame) -> np.ndarray:
        """
        Predict probability server wins each point.
        
        Parameters
        ----------
        points : pd.DataFrame
            Points to predict
            
        Returns
        -------
        np.ndarray
            Probabilities (shape: n_points, 2), [:, 1] is P(server wins)
        """
        if len(points) == 0:
            raise ValueError("Cannot predict on empty DataFrame")
        
        X = self._build_features(points, fit=False)
        
        if X.shape[0] == 0:
            raise ValueError(
                f"Feature matrix has 0 rows after building features. "
                f"Check that points DataFrame has required columns and valid data."
            )
        
        return self.clf.predict_proba(X)
    
    def predict(self, points: pd.DataFrame) -> np.ndarray:
        """
        Predict binary outcomes.
        
        Parameters
        ----------
        points : pd.DataFrame
            Points to predict
            
        Returns
        -------
        np.ndarray
            Binary predictions (1 = server wins, 0 = returner wins)
        """
        return self.clf.predict(self._build_features(points, fit=False))
    
    def _build_features(self, points: pd.DataFrame, fit: bool = False) -> sparse.csr_matrix:
        """
        Build sparse feature matrix from points.
        
        Parameters
        ----------
        points : pd.DataFrame
            Point data
        fit : bool
            Whether to fit encoders (True for training, False for prediction)
            
        Returns
        -------
        sparse.csr_matrix
            Feature matrix
        """
        # Base: player encodings
        if fit:
            X_base = self.encoder.fit_transform(points)
        else:
            X_base = self.encoder.transform(points)
        
        # Add momentum features
        if self.use_momentum:
            momentum_cols = [
                "srv_win_rate_L5", "srv_win_rate_L10", "srv_win_rate_L20",
                "ret_win_rate_L5", "ret_win_rate_L10", "ret_win_rate_L20",
                "momentum_shift_L10", "srv_streak", "ret_streak",
            ]
            
            available = [c for c in momentum_cols if c in points.columns]
            
            if available:
                if fit:
                    self.momentum_features = available
                    self.continuous_features.extend(available)
        
        # Add context features
        if self.use_context:
            context_cols = [
                "is_breakpoint", "is_set_point", "is_match_point",
                "game_deficit", "must_hold", "serving_for_set",
                "high_pressure", "total_games_in_set",
            ]
            
            available = [c for c in context_cols if c in points.columns]
            
            if available:
                if fit:
                    self.context_features = available
                    # Only continuous features need scaling
                    continuous_context = ["game_deficit", "total_games_in_set"]
                    self.continuous_features.extend([c for c in continuous_context if c in available])
        
        # Add ELO features
        if self.use_elo:
            elo_cols = [
                "elo_diff_norm", "elo_diff_surface_norm",
                "srv_elo", "ret_elo",
            ]
            
            available = [c for c in elo_cols if c in points.columns]
            
            if available:
                if fit:
                    self.elo_features = available
                    self.continuous_features.extend(available)
        
        # Collect all continuous features
        all_continuous = self.momentum_features + self.context_features + self.elo_features
        
        if all_continuous:
            X_continuous = points[all_continuous].fillna(0).values
            
            # Scale continuous features
            if fit and self.scaler is not None:
                X_continuous = self.scaler.fit_transform(X_continuous)
            elif self.scaler is not None:
                X_continuous = self.scaler.transform(X_continuous)
            
            X_continuous = sparse.csr_matrix(X_continuous)
            X_base = sparse.hstack([X_base, X_continuous], format="csr")
        
        return X_base
    
    def get_point_prob_function(self) -> callable:
        """
        Get a function to compute point probabilities from player names.
        
        Returns
        -------
        callable
            Function(server_name, returner_name) -> float
        """
        return p_server_wins_point_lookup(
            self.serve_params,
            self.return_params,
            self.intercept
        )
    
    def get_top_players(self, n: int = 10) -> Dict[str, pd.DataFrame]:
        """
        Get top players by serve and return strength.
        
        Parameters
        ----------
        n : int
            Number of top players to return
            
        Returns
        -------
        dict
            {"serve": DataFrame, "return": DataFrame}
        """
        serve_df = pd.DataFrame(
            list(self.serve_params.items()),
            columns=["player", "serve_strength"]
        ).sort_values("serve_strength", ascending=False).head(n)
        
        return_df = pd.DataFrame(
            list(self.return_params.items()),
            columns=["player", "return_strength"]
        ).sort_values("return_strength", ascending=True).head(n)  # Lower is better for return
        
        return {"serve": serve_df, "return": return_df}


def train_test_split_temporal(
    points: pd.DataFrame,
    test_size: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split points into train/test by date, respecting match boundaries.
    
    Parameters
    ----------
    points : pd.DataFrame
        Must have match_id and tourney_date
    test_size : float
        Fraction of matches to use for testing
        
    Returns
    -------
    train_points : pd.DataFrame
        Training points
    test_points : pd.DataFrame
        Test points
    """
    # Get unique matches sorted by date
    match_dates = points.groupby("match_id")["tourney_date"].min().sort_values()
    
    # Split matches
    n_matches = len(match_dates)
    n_train = int(n_matches * (1 - test_size))
    
    train_match_ids = set(match_dates.index[:n_train])
    test_match_ids = set(match_dates.index[n_train:])
    
    train_points = points[points["match_id"].isin(train_match_ids)].copy()
    test_points = points[points["match_id"].isin(test_match_ids)].copy()
    
    print(f"Train: {len(train_match_ids)} matches, {len(train_points)} points")
    print(f"Test: {len(test_match_ids)} matches, {len(test_points)} points")
    print(f"Train date range: {train_points['tourney_date'].min()} to {train_points['tourney_date'].max()}")
    print(f"Test date range: {test_points['tourney_date'].min()} to {test_points['tourney_date'].max()}")
    
    return train_points, test_points


def cross_validate_temporal(
    points: pd.DataFrame,
    model: PointPredictionModel,
    n_splits: int = 5
) -> Dict[str, list]:
    """
    Perform time-series cross-validation with expanding window.
    
    Parameters
    ----------
    points : pd.DataFrame
        All points
    model : PointPredictionModel
        Model to evaluate
    n_splits : int
        Number of CV splits
        
    Returns
    -------
    dict
        Metrics for each split
    """
    from ..evaluation.metrics import TennisMetrics
    
    match_dates = points.groupby("match_id")["tourney_date"].min().sort_values()
    
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    results = {
        "log_loss": [],
        "brier": [],
        "accuracy": [],
    }
    
    for i, (train_idx, test_idx) in enumerate(tscv.split(match_dates)):
        print(f"\nFold {i+1}/{n_splits}")
        
        train_matches = set(match_dates.iloc[train_idx].index)
        test_matches = set(match_dates.iloc[test_idx].index)
        
        train_mask = points["match_id"].isin(train_matches)
        test_mask = points["match_id"].isin(test_matches)
        
        train_pts = points[train_mask]
        test_pts = points[test_mask]
        
        # Fit
        model.fit(train_pts)
        
        # Predict
        proba = model.predict_proba(test_pts)[:, 1]
        y_true = test_pts["server_won_point"].to_numpy()
        
        # Evaluate
        metrics = TennisMetrics.evaluate(y_true, proba)
        
        for k, v in metrics.items():
            if k in results:
                results[k].append(v)
        
        print(f"  Log loss: {metrics['log_loss']:.4f}")
        print(f"  Brier: {metrics['brier']:.4f}")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
    
    # Print mean ± std
    print("\n" + "="*50)
    print("Cross-validation results:")
    for metric, values in results.items():
        mean = np.mean(values)
        std = np.std(values)
        print(f"  {metric}: {mean:.4f} ± {std:.4f}")
    
    return results
