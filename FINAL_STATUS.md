# Tennis Prediction Model - Final Status & Next Steps

## 🎯 Current Performance

### Baseline (Player Identity Only)
- **Log Loss**: 0.6637
- **Accuracy**: 61.6%
- **ROC AUC**: 0.54
- **BP Hold Rate**: 59% ✅ (realistic!)

### Full Model (Player + ELO + Momentum + Context)
- **Log Loss**: 0.6613 (0.4% improvement)
- **Accuracy**: 61.8%
- **ROC AUC**: 0.55
- **BP Hold Rate**: 59% ✅

## ✅ What's Working

1. **Data pipeline**: Robust, handles schema variations
2. **ELO system**: 10,476/10,513 matches (99.6% coverage)
3. **Break point detection**: Using actual flags, 59% hold rate (matches ATP)
4. **Feature scaling**: Converges properly now
5. **Code quality**: Production-ready, modular, testable

## ⚠️ Main Bottleneck: 25% Unknown Players

**The Problem**:
- Test set (2021-2024) has 99K points from players never in training (2011-2021)
- These players get **zero weight** from player identity features
- Only ELO/momentum/context can help them, which isn't enough

**Why It Happens**:
- Natural player turnover (retirements, new players)
- Training on 2011-2021, testing on 2021-2024
- Need features that **transfer** to unknown players

## 📊 Feature Impact Analysis

| Feature Set | Added To | Log Loss | Improvement | Comment |
|------------|----------|----------|-------------|---------|
| Player Identity | - | 0.6637 | baseline | Strong but limited |
| + ELO | baseline | 0.6597 | +0.6% | Helps unknown players |
| + Momentum | baseline | 0.6264 | +5.6% | **Best addition!** |
| + Context | baseline | 0.6266 | +5.6% | Comparable to momentum |
| **+ ALL (scaled)** | baseline | **0.6613** | **+0.4%** | ❌ Worse than momentum alone! |

**Key Insight**: Something is wrong when combining all features. Momentum alone gave 5.6% improvement, but adding ELO made it worse.

## 🐛 Likely Issues

### Issue 1: Feature Interaction Problems
ELO + Momentum may be **redundant** or **conflicting**:
- ELO captures overall skill
- Momentum captures recent form
- Model may be confused about which to use

**Solution**: Try different combinations:
```python
# Test each separately
model_momentum = PointPredictionModel(use_elo=False, use_momentum=True, use_context=False)
model_elo = PointPredictionModel(use_elo=True, use_momentum=False, use_context=False)
model_context = PointPredictionModel(use_elo=False, use_momentum=False, use_context=True)

# Then try pairs
model_elo_momentum = PointPredictionModel(use_elo=True, use_momentum=True, use_context=False)
```

### Issue 2: ELO Features May Be Too Strong
ELO difference ranges from -649 to 649, even after normalization it might dominate.

**Solution**: Try without normalized ELO columns:
```python
# In elo.py, remove these from features:
# df['srv_elo'] and df['ret_elo']
# Only keep: elo_diff_norm, elo_diff_surface_norm
```

### Issue 3: Cold Start in Momentum
First ~10 points of each match have no momentum history (filled with 0).

**Solution**: Use ELO as initialization:
```python
# In momentum.py
df['srv_win_rate_L10'] = df['srv_win_rate_L10'].fillna(
    df['srv_elo'].map(lambda x: 1/(1 + 10**(-x/400))) if 'srv_elo' in df else 0.5
)
```

## 🎯 Recommended Next Steps (Priority Order)

### Priority 1: Ablation Study (Immediate)
Test each feature set independently to see what's actually helping:

```python
# Add to example_usage.py
configs = [
    ("Baseline", False, False, False),
    ("+ Momentum", False, True, False),
    ("+ Context", False, False, True),
    ("+ ELO", True, False, False),
    ("+ ELO + Momentum", True, True, False),
    ("+ ELO + Context", True, False, True),
    ("+ Momentum + Context", False, True, True),
    ("+ ALL", True, True, True),
]

for name, use_elo, use_momentum, use_context in configs:
    model = PointPredictionModel(use_elo, use_momentum, use_context)
    model.fit(train_points)
    proba = model.predict_proba(test_points)[:, 1]
    ll = log_loss(y_test, proba)
    print(f"{name:25s} Log Loss: {ll:.4f}")
```

**Expected outcome**: Find which features actually help

### Priority 2: Fix Unknown Player Problem
The 25% unknown players is killing you. Options:

**Option A: Use only recent training data**
```python
# Only train on 2018-2021 instead of 2011-2021
# Fewer unknown players, but less training data
recent_matches = matches[matches['year'] >= 2018]
recent_points = points[points['year'] >= 2018]
```

**Option B: Add hierarchical features**
```python
# Features that transfer to unknown players:
# - "Is this server left-handed?" (if data available)
# - "Server height" (if available)
# - "Is this a men's or women's match?"
# - "What round is this?" (early rounds have more unknown players)
```

**Option C: Use ranking as feature**
```python
# If ATP/WTA rankings available:
df['srv_rank'] = df['server_key'].map(rankings_dict)
df['ret_rank'] = df['returner_key'].map(rankings_dict)
# Unknown players get rank = 500 (unranked)
```

### Priority 3: Try GBT Model
LightGBM might handle feature interactions better:

```python
from lightgbm import LGBMClassifier

# Replace LogisticRegression in point_model.py:
self.clf = LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    num_leaves=31,
    min_child_samples=100,
)
```

**Why**: GBT can learn non-linear interactions (e.g., "momentum matters more in close games")

### Priority 4: Better Regularization
Current model might be overfitting on player identities:

```python
# Try stronger regularization:
clf = LogisticRegression(
    solver="lbfgs",
    C=0.1,  # Was 1.0, try 0.1 (stronger regularization)
    max_iter=1000,
    penalty='l1',  # Try L1 instead of L2
    solver='saga',  # saga supports L1
)
```

## 📈 Expected Performance Ceiling

With current data and approach:

| Scenario | Expected Log Loss | Notes |
|----------|------------------|-------|
| Current (all features, logistic) | 0.66 | Baseline |
| Fixed feature combinations | 0.62-0.63 | If momentum/context work together |
| + Better unknown player handling | 0.60-0.62 | Reduce 25% unknown to <10% |
| + LightGBM | 0.58-0.60 | Non-linear interactions |
| + Rankings/ATP data | 0.56-0.58 | External data helps |
| **Realistic best case** | **0.56-0.58** | All of the above |
| Theoretical ceiling | 0.50-0.52 | With perfect features |

## 🔍 Diagnostic Commands

### Check Feature Importance
```python
# After training full_model:
import pandas as pd
coefs = full_model.clf.coef_[0]
feature_names = (full_model.encoder.get_feature_names() + 
                 full_model.momentum_features + 
                 full_model.context_features + 
                 full_model.elo_features)

importance = pd.DataFrame({
    'feature': feature_names,
    'coef': coefs
}).sort_values('coef', key=abs, ascending=False)

print(importance.head(20))  # Top 20 features
```

### Check Unknown Player Performance
```python
# Split test set by known vs unknown players
known_mask = test_points['server_key'].isin(train_points['server_key'].unique())

print(f"Known players: {known_mask.sum()} points")
print(f"Log loss: {log_loss(y_test[known_mask], proba[known_mask]):.4f}")

print(f"\nUnknown players: {(~known_mask).sum()} points")
print(f"Log loss: {log_loss(y_test[~known_mask], proba[~known_mask]):.4f}")
```

### Analyze Which Features Have Non-Zero Coefficients
```python
non_zero = importance[abs(importance['coef']) > 0.01]
print(f"{len(non_zero)} features with |coef| > 0.01")
print(f"Momentum features: {sum('win_rate' in f or 'streak' in f for f in non_zero['feature'])}")
print(f"ELO features: {sum('elo' in f for f in non_zero['feature'])}")
print(f"Context features: {sum(f in ['is_breakpoint', 'high_pressure'] for f in non_zero['feature'])}")
```

## 💡 Key Insights

1. **Momentum alone works well** (5.6% improvement)
2. **Combining features made it worse** (suggests interaction problems)
3. **Unknown players are the main issue** (25% of test set)
4. **Break points now correctly identified** (59% hold rate)
5. **ELO system working** (99.6% match coverage)

## 🎬 What To Do Right Now

1. **Run ablation study** to see which features help
2. **Check if momentum + context (no ELO)** performs best
3. **Analyze unknown player performance** separately
4. **Consider training on more recent data** (2018-2024 instead of 2011-2024)

## 📝 Bottom Line

You have a **solid foundation** but need to:
1. Figure out why combining features hurts (likely ELO vs momentum conflict)
2. Handle unknown players better (biggest bottleneck)
3. May need external data (rankings, serve stats) for next level

The good news: Your momentum and context features DO work (5.6% improvement). The bad news: Something about how they're combined with ELO is causing issues.

**My recommendation**: Start with the ablation study to diagnose the problem.
