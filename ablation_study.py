#!/usr/bin/env python3
"""
Ablation study: Test each feature set independently and in combination.

This will show you which features actually help and which are causing problems.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, accuracy_score, roc_auc_score

from tennis_model.data import load_data, parse_server
from tennis_model.features import add_momentum_features, add_context_features, add_elo_features
from tennis_model.models import PointPredictionModel, train_test_split_temporal


def run_ablation_study(data_dir="/Users/pbandaru/repos/tennis_slam_pointbypoint"):
    """
    Test all feature combinations systematically.
    
    This will show which features help and which hurt.
    """
    
    print("="*80)
    print("TENNIS MODEL ABLATION STUDY")
    print("="*80)
    print()
    
    # Load data once
    print("Loading data...")
    matches, points = load_data(data_dir)
    points = parse_server(points)
    
    # Add ALL features (we'll selectively use them)
    print("\nAdding all features...")
    print("  ELO...")
    points = add_elo_features(points, matches)
    print("  Momentum...")
    points = add_momentum_features(points, windows=[5, 10, 20])
    print("  Context...")
    points = add_context_features(points)
    
    # Split once
    print("\nSplitting data...")
    train_points, test_points = train_test_split_temporal(points, test_size=0.2)
    y_test = test_points["server_won_point"].to_numpy()
    
    # Test configurations
    configs = [
        # Individual features
        ("Baseline (Player Only)", False, False, False),
        ("Player + ELO", True, False, False),
        ("Player + Momentum", False, True, False),
        ("Player + Context", False, False, True),
        
        # Pairs
        ("Player + ELO + Momentum", True, True, False),
        ("Player + ELO + Context", True, False, True),
        ("Player + Momentum + Context", False, True, True),
        
        # All
        ("Player + ALL", True, True, True),
    ]
    
    results = []
    
    print("\n" + "="*80)
    print("TESTING FEATURE COMBINATIONS")
    print("="*80)
    print()
    
    for name, use_elo, use_momentum, use_context in configs:
        print(f"Testing: {name}")
        print(f"  Features: ELO={use_elo}, Momentum={use_momentum}, Context={use_context}")
        
        try:
            # Train model
            model = PointPredictionModel(
                use_elo=use_elo,
                use_momentum=use_momentum,
                use_context=use_context,
                max_iter=1000,
            )
            model.fit(train_points)
            
            # Predict
            proba = model.predict_proba(test_points)[:, 1]
            
            # Evaluate
            ll = log_loss(y_test, proba)
            acc = accuracy_score(y_test, (proba >= 0.5).astype(int))
            auc = roc_auc_score(y_test, proba)
            
            # Store results
            results.append({
                'name': name,
                'use_elo': use_elo,
                'use_momentum': use_momentum,
                'use_context': use_context,
                'log_loss': ll,
                'accuracy': acc,
                'roc_auc': auc,
            })
            
            print(f"  ✓ Log Loss: {ll:.4f}")
            print(f"    Accuracy: {acc:.4f}")
            print(f"    ROC AUC:  {auc:.4f}")
            print()
            
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            print()
            results.append({
                'name': name,
                'use_elo': use_elo,
                'use_momentum': use_momentum,
                'use_context': use_context,
                'log_loss': np.nan,
                'accuracy': np.nan,
                'roc_auc': np.nan,
                'error': str(e),
            })
    
    # Create results dataframe
    results_df = pd.DataFrame(results)
    
    # Sort by log loss (best first)
    results_df = results_df.sort_values('log_loss')
    
    # Print summary
    print("\n" + "="*80)
    print("ABLATION STUDY RESULTS (sorted by log loss)")
    print("="*80)
    print()
    
    print(results_df[['name', 'log_loss', 'accuracy', 'roc_auc']].to_string(index=False))
    
    # Compute improvements vs baseline
    baseline_ll = results_df[results_df['name'].str.contains('Baseline')]['log_loss'].values[0]
    results_df['improvement_vs_baseline'] = baseline_ll - results_df['log_loss']
    results_df['improvement_pct'] = (results_df['improvement_vs_baseline'] / baseline_ll * 100)
    
    print("\n" + "="*80)
    print("IMPROVEMENTS VS BASELINE")
    print("="*80)
    print()
    
    improvement_cols = ['name', 'log_loss', 'improvement_vs_baseline', 'improvement_pct']
    print(results_df[improvement_cols].to_string(index=False))
    
    # Find best combination
    best = results_df.iloc[0]
    print("\n" + "="*80)
    print("BEST CONFIGURATION")
    print("="*80)
    print()
    print(f"Name: {best['name']}")
    print(f"Log Loss: {best['log_loss']:.4f}")
    print(f"Improvement: {best['improvement_vs_baseline']:.4f} ({best['improvement_pct']:.1f}%)")
    print(f"Features:")
    print(f"  - ELO: {best['use_elo']}")
    print(f"  - Momentum: {best['use_momentum']}")
    print(f"  - Context: {best['use_context']}")
    
    # Analyze feature interactions
    print("\n" + "="*80)
    print("FEATURE INTERACTION ANALYSIS")
    print("="*80)
    print()
    
    # Does ELO help?
    elo_only = results_df[results_df['name'] == 'Player + ELO']['log_loss'].values[0]
    elo_improvement = baseline_ll - elo_only
    print(f"ELO alone: {elo_improvement:.4f} improvement ({elo_improvement/baseline_ll*100:.1f}%)")
    
    # Does Momentum help?
    mom_only = results_df[results_df['name'] == 'Player + Momentum']['log_loss'].values[0]
    mom_improvement = baseline_ll - mom_only
    print(f"Momentum alone: {mom_improvement:.4f} improvement ({mom_improvement/baseline_ll*100:.1f}%)")
    
    # Does Context help?
    ctx_only = results_df[results_df['name'] == 'Player + Context']['log_loss'].values[0]
    ctx_improvement = baseline_ll - ctx_only
    print(f"Context alone: {ctx_improvement:.4f} improvement ({ctx_improvement/baseline_ll*100:.1f}%)")
    
    # Does ELO + Momentum work together?
    elo_mom = results_df[results_df['name'] == 'Player + ELO + Momentum']['log_loss'].values[0]
    elo_mom_improvement = baseline_ll - elo_mom
    expected_if_additive = elo_improvement + mom_improvement
    print(f"\nELO + Momentum: {elo_mom_improvement:.4f} improvement")
    print(f"Expected if additive: {expected_if_additive:.4f}")
    print(f"Interaction effect: {elo_mom_improvement - expected_if_additive:.4f}")
    if elo_mom_improvement < expected_if_additive:
        print("  ⚠️ NEGATIVE interaction - features conflict!")
    else:
        print("  ✓ POSITIVE interaction - features complement!")
    
    # Save results
    results_df.to_csv('ablation_results.csv', index=False)
    print(f"\n✓ Results saved to ablation_results.csv")
    
    return results_df


if __name__ == "__main__":
    import sys
    
    data_dir = "/Users/pbandaru/repos/tennis_slam_pointbypoint"
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    
    results = run_ablation_study(data_dir)
