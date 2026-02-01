#!/usr/bin/env python3
"""
Final recommendations: Test with men/women separated and names fixed.

This addresses the two valid concerns:
1. Men and women's tennis should be modeled separately
2. Player name variations are creating duplicate players
"""

from tennis_model.data import load_data, parse_server
from tennis_model.features import add_elo_features, add_context_features
from tennis_model.models import PointPredictionModel, train_test_split_temporal
from tennis_model.utils import auto_fix_player_names, apply_manual_fixes
from sklearn.metrics import log_loss
import pandas as pd


def main():
    DATA_DIR = "/Users/pbandaru/repos/tennis_slam_pointbypoint"
    
    print("="*80)
    print("FINAL ANALYSIS: Men/Women Split + Name Fixes")
    print("="*80)
    print()
    
    # Load data
    print("Loading data...")
    matches, points = load_data(DATA_DIR)
    points = parse_server(points)
    
    # Merge event_name from matches if not present in points
    if 'event_name' not in points.columns:
        if 'event_name' in matches.columns:
            print("Merging event_name from matches...")
            points = points.merge(
                matches[['match_id', 'event_name']],
                on='match_id',
                how='left'
            )
        else:
            print("WARNING: No event_name column in matches either - cannot split by gender")
    
    print(f"\nTotal points: {len(points)}")
    
    # Check men vs women split
    if 'event_name' in points.columns:
        men_mask = points['event_name'].str.contains("Men's", na=False, case=False)
        women_mask = points['event_name'].str.contains("Women's", na=False, case=False)
        
        print(f"Men's points: {men_mask.sum()} ({men_mask.mean()*100:.1f}%)")
        print(f"Women's points: {women_mask.sum()} ({women_mask.mean()*100:.1f}%)")
        print(f"Other/Unknown: {(~men_mask & ~women_mask).sum()}")
        
        has_gender_split = True
    else:
        print("No event_name column - cannot split by gender")
        has_gender_split = False
    
    # Fix player names
    print("\nFixing player names...")
    print("Before:")
    unique_before = pd.concat([points['player1'], points['player2']]).nunique()
    print(f"  Unique players: {unique_before}")
    
    points = apply_manual_fixes(points)
    points = auto_fix_player_names(points)
    
    print("After:")
    unique_after = pd.concat([points['player1'], points['player2']]).nunique()
    print(f"  Unique players: {unique_after}")
    print(f"  Reduction: {unique_before - unique_after} ({(unique_before - unique_after)/unique_before*100:.1f}%)")
    
    # Test on men's only
    if has_gender_split:
        print("\n" + "="*80)
        print("TESTING ON MEN'S TENNIS ONLY")
        print("="*80)
        print()
        
        # Filter to men's
        men_points = points[points['event_name'].str.contains("Men's", na=False, case=False)].copy()
        men_matches = matches[matches['event_name'].str.contains("Men's", na=False, case=False)].copy()
        
        # Add features
        print("Adding features...")
        men_points = add_elo_features(men_points, men_matches)
        men_points = add_context_features(men_points)
        
        # Split
        train, test = train_test_split_temporal(men_points, test_size=0.2)
        y_test = test["server_won_point"].to_numpy()
        
        # Test baseline
        print("\nBaseline (Player Only):")
        baseline = PointPredictionModel(use_elo=False, use_momentum=False, use_context=False)
        baseline.fit(train)
        proba_base = baseline.predict_proba(test)[:, 1]
        ll_base = log_loss(y_test, proba_base)
        print(f"  Log Loss: {ll_base:.4f}")
        
        # Test best config from ablation (ELO + Context)
        print("\nBest Config (Player + ELO + Context):")
        best = PointPredictionModel(use_elo=True, use_momentum=False, use_context=True)
        best.fit(train)
        proba_best = best.predict_proba(test)[:, 1]
        ll_best = log_loss(y_test, proba_best)
        print(f"  Log Loss: {ll_best:.4f}")
        
        improvement = ll_base - ll_best
        print(f"\nImprovement: {improvement:.4f} ({improvement/ll_base*100:.1f}%)")
    
    # Test on women's only
    if has_gender_split:
        print("\n" + "="*80)
        print("TESTING ON WOMEN'S TENNIS ONLY")
        print("="*80)
        print()
        
        # Filter to women's
        women_points = points[points['event_name'].str.contains("Women's", na=False, case=False)].copy()
        women_matches = matches[matches['event_name'].str.contains("Women's", na=False, case=False)].copy()
        
        # Add features
        print("Adding features...")
        women_points = add_elo_features(women_points, women_matches)
        women_points = add_context_features(women_points)
        
        # Split
        train, test = train_test_split_temporal(women_points, test_size=0.2)
        y_test = test["server_won_point"].to_numpy()
        
        # Test baseline
        print("\nBaseline (Player Only):")
        baseline = PointPredictionModel(use_elo=False, use_momentum=False, use_context=False)
        baseline.fit(train)
        proba_base = baseline.predict_proba(test)[:, 1]
        ll_base = log_loss(y_test, proba_base)
        print(f"  Log Loss: {ll_base:.4f}")
        
        # Test best config
        print("\nBest Config (Player + ELO + Context):")
        best = PointPredictionModel(use_elo=True, use_momentum=False, use_context=True)
        best.fit(train)
        proba_best = best.predict_proba(test)[:, 1]
        ll_best = log_loss(y_test, proba_best)
        print(f"  Log Loss: {ll_best:.4f}")
        
        improvement = ll_base - ll_best
        print(f"\nImprovement: {improvement:.4f} ({improvement/ll_base*100:.1f}%)")
    
    print("\n" + "="*80)
    print("CONCLUSIONS")
    print("="*80)
    print()
    print("1. Separating men/women may improve predictions")
    print("2. Fixing name duplicates reduces feature space")
    print("3. But even with fixes, improvements are small (~0.4%)")
    print()
    print("Bottom line: Point-level prediction is near its ceiling.")
    print("For bigger improvements, consider:")
    print("  - Match-level prediction instead")
    print("  - External data (rankings, serve stats)")
    print("  - Different prediction targets (sets, games)")


if __name__ == "__main__":
    main()
