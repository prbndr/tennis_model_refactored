"""
Evaluation metrics for tennis prediction models.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score, roc_auc_score
from sklearn.calibration import calibration_curve
from typing import Dict, Optional


class TennisMetrics:
    """Tennis-specific evaluation metrics."""
    
    @staticmethod
    def evaluate(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Compute standard classification metrics.
        
        Parameters
        ----------
        y_true : np.ndarray
            True labels (1 = server won, 0 = returner won)
        y_pred_proba : np.ndarray
            Predicted probabilities for server winning
        threshold : float
            Decision threshold for binary predictions
            
        Returns
        -------
        dict
            Metrics dictionary
        """
        y_pred = (y_pred_proba >= threshold).astype(int)
        
        metrics = {
            "log_loss": log_loss(y_true, y_pred_proba),
            "brier": brier_score_loss(y_true, y_pred_proba),
            "accuracy": accuracy_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_pred_proba),
        }
        
        return metrics
    
    @staticmethod
    def swing_analysis(points: pd.DataFrame, quantile: float = 0.95) -> Dict[str, float]:
        """
        Analyze probability swings and high-leverage points.
        
        Parameters
        ----------
        points : pd.DataFrame
            Must have _abs_swing and server_won_point columns
        quantile : float
            Quantile threshold for "big swing"
            
        Returns
        -------
        dict
            Swing statistics
        """
        if "_abs_swing" not in points.columns:
            return {}
        
        threshold = points["_abs_swing"].quantile(quantile)
        
        # Basic swing stats
        stats = {
            "mean_swing": points["_abs_swing"].mean(),
            "median_swing": points["_abs_swing"].median(),
            f"p{int(quantile*100)}_swing": threshold,
            "pct_zero_swing": (points["_abs_swing"] == 0).mean(),
            "pct_big_swing": (points["_abs_swing"] >= threshold).mean(),
        }
        
        # Accuracy on high-leverage points
        if "p_match_p1" in points.columns:
            high_leverage = points[points["_abs_swing"] >= threshold]
            
            if len(high_leverage) > 0:
                # Did the model correctly predict who would win high-leverage points?
                pred_correct = (
                    (high_leverage["server_won_point"] == 1) &
                    (high_leverage["p_match_p1"] > 0.5)
                ) | (
                    (high_leverage["server_won_point"] == 0) &
                    (high_leverage["p_match_p1"] < 0.5)
                )
                
                stats["high_leverage_accuracy"] = pred_correct.mean()
        
        return stats
    
    @staticmethod
    def calibration_by_situation(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        situations: pd.Series,
        n_bins: int = 10
    ) -> Dict[str, tuple]:
        """
        Compute calibration curves for different situations.
        
        Parameters
        ----------
        y_true : np.ndarray
            True labels
        y_pred_proba : np.ndarray
            Predicted probabilities
        situations : pd.Series
            Situation labels (e.g., "break point", "normal point")
        n_bins : int
            Number of calibration bins
            
        Returns
        -------
        dict
            {situation: (prob_true, prob_pred)} for each situation
        """
        calibrations = {}
        
        for situation in situations.unique():
            mask = (situations == situation).to_numpy()
            
            if mask.sum() < n_bins * 10:  # Skip if too few points
                continue
            
            prob_true, prob_pred = calibration_curve(
                y_true[mask],
                y_pred_proba[mask],
                n_bins=n_bins,
                strategy='uniform'
            )
            
            calibrations[situation] = (prob_true, prob_pred)
        
        return calibrations
    
    @staticmethod
    def momentum_impact(points: pd.DataFrame) -> Dict[str, float]:
        """
        Measure how much momentum features improve predictions.
        
        Compares prediction variance with and without momentum.
        
        Parameters
        ----------
        points : pd.DataFrame
            Must have p_pt_srv (base prediction) and momentum features
            
        Returns
        -------
        dict
            Statistics about momentum impact
        """
        if "p_pt_srv" not in points.columns:
            return {}
        
        stats = {
            "base_pred_variance": points["p_pt_srv"].var(),
        }
        
        # If we have momentum-adjusted predictions
        if "p_pt_srv_with_momentum" in points.columns:
            stats["momentum_pred_variance"] = points["p_pt_srv_with_momentum"].var()
            stats["variance_increase_pct"] = (
                (stats["momentum_pred_variance"] - stats["base_pred_variance"]) /
                stats["base_pred_variance"] * 100
            )
        
        return stats
    
    @staticmethod
    def breakpoint_analysis(points: pd.DataFrame) -> Dict[str, float]:
        """
        Analyze model performance on break points specifically.
        
        Parameters
        ----------
        points : pd.DataFrame
            Must have is_breakpoint column
            
        Returns
        -------
        dict
            Break point statistics
        """
        if "is_breakpoint" not in points.columns:
            return {}
        
        bp_points = points[points["is_breakpoint"] == 1]
        regular_points = points[points["is_breakpoint"] == 0]
        
        stats = {
            "n_breakpoints": len(bp_points),
            "pct_breakpoints": len(bp_points) / len(points),
        }
        
        if "server_won_point" in bp_points.columns:
            stats["bp_held_rate"] = bp_points["server_won_point"].mean()
            stats["regular_held_rate"] = regular_points["server_won_point"].mean()
            stats["bp_vs_regular_diff"] = stats["bp_held_rate"] - stats["regular_held_rate"]
        
        return stats
    
    @staticmethod
    def print_summary(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        points: Optional[pd.DataFrame] = None
    ):
        """
        Print comprehensive evaluation summary.
        
        Parameters
        ----------
        y_true : np.ndarray
            True labels
        y_pred_proba : np.ndarray
            Predicted probabilities
        points : pd.DataFrame, optional
            Full point data for additional analyses
        """
        print("="*60)
        print("MODEL EVALUATION SUMMARY")
        print("="*60)
        
        # Basic metrics
        metrics = TennisMetrics.evaluate(y_true, y_pred_proba)
        print("\nClassification Metrics:")
        print(f"  Log Loss:  {metrics['log_loss']:.4f}")
        print(f"  Brier:     {metrics['brier']:.4f}")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  ROC AUC:   {metrics['roc_auc']:.4f}")
        
        # Calibration
        prob_true, prob_pred = calibration_curve(y_true, y_pred_proba, n_bins=10)
        print("\nCalibration (sample bins):")
        for i in range(0, len(prob_pred), 2):
            print(f"  Predicted {prob_pred[i]:.2f} → Actual {prob_true[i]:.2f}")
        
        # Tennis-specific analyses (if data provided)
        if points is not None:
            # Swing analysis
            if "_abs_swing" in points.columns:
                swing_stats = TennisMetrics.swing_analysis(points)
                print("\nSwing Analysis:")
                print(f"  Mean swing:     {swing_stats.get('mean_swing', 0):.4f}")
                print(f"  Zero swing:     {swing_stats.get('pct_zero_swing', 0):.1%}")
                print(f"  Big swings (95th): {swing_stats.get('pct_big_swing', 0):.1%}")
                if "high_leverage_accuracy" in swing_stats:
                    print(f"  High-leverage accuracy: {swing_stats['high_leverage_accuracy']:.4f}")
            
            # Break point analysis
            bp_stats = TennisMetrics.breakpoint_analysis(points)
            if bp_stats:
                print("\nBreak Point Analysis:")
                print(f"  Break points:   {bp_stats.get('pct_breakpoints', 0):.1%} of all points")
                print(f"  BP hold rate:   {bp_stats.get('bp_held_rate', 0):.1%}")
                print(f"  Regular hold:   {bp_stats.get('regular_held_rate', 0):.1%}")
        
        print("="*60)


class ProbabilityValidator:
    """Validate probability calculations for consistency."""
    
    @staticmethod
    def validate_chain(points: pd.DataFrame) -> Dict[str, float]:
        """
        Verify point → game → set → match probability chain.
        
        Parameters
        ----------
        points : pd.DataFrame
            Must have p_match_p1, pt_winner_key, p1key columns
            
        Returns
        -------
        dict
            Validation statistics
        """
        checks = {}
        
        # 1. Monotonicity: P(match) should increase when p1 wins points
        df_sorted = points.sort_values(["match_id", "set_no", "game_no", "pt_no"])
        df_sorted["p_match_p1_prev"] = df_sorted.groupby("match_id")["p_match_p1"].shift(1)
        df_sorted["p1_won_point"] = (df_sorted["pt_winner_key"] == df_sorted["p1key"]).astype(int)
        
        # When p1 wins, p_match should increase (or stay same if already 1.0)
        p1_wins = df_sorted[
            (df_sorted["p1_won_point"] == 1) &
            (df_sorted["p_match_p1_prev"].notna())
        ]
        
        if len(p1_wins) > 0:
            monotonic = (p1_wins["p_match_p1"] >= p1_wins["p_match_p1_prev"]).mean()
            checks["monotonicity"] = monotonic
        
        # 2. Complementarity: sum of probabilities
        if "p_match_p2" in df_sorted.columns:
            prob_sum = (df_sorted["p_match_p1"] + df_sorted["p_match_p2"]).mean()
            checks["prob_sum_mean"] = prob_sum
            checks["prob_sum_close_to_1"] = (abs(prob_sum - 1.0) < 0.01)
        
        # 3. Range check
        checks["min_prob"] = df_sorted["p_match_p1"].min()
        checks["max_prob"] = df_sorted["p_match_p1"].max()
        checks["all_in_range"] = (
            (df_sorted["p_match_p1"] >= 0).all() and
            (df_sorted["p_match_p1"] <= 1).all()
        )
        
        return checks
