# Tennis Prediction Model: Comprehensive Improvement Plan

## Executive Summary

The current model is **mathematically sound** but **feature-poor**. It relies solely on player identity (serve/return coefficients) without incorporating in-match dynamics. The 89% zero-swing rate confirms this: predictions barely update during matches.

---

## Part 1: Code Quality Improvements

### 1.1 Immediate Refactoring

**Problem**: Monolithic notebook with repeated patterns
**Solution**: Modular architecture

```python
# tennis_model/
#   __init__.py
#   data/
#     loader.py        # load_concat_matches, load_concat_csv
#     parser.py        # score_to_pts, to_side
#   features/
#     base.py          # player encodings
#     momentum.py      # NEW: in-match features
#     context.py       # NEW: situational features
#   models/
#     probability.py   # game_win_prob_from_points, set_win_prob_dp
#     point_model.py   # LogisticRegression wrapper
#     ensemble.py      # NEW: model combinations
#   evaluation/
#     metrics.py       # custom tennis metrics
#     calibration.py   # calibration curves
```

**Benefits**:
- Testable components
- Reusable probability calculations
- Easier to iterate on features

### 1.2 Data Pipeline Improvements

**Current Issue**: No validation of probability consistency

```python
class ProbabilityValidator:
    """Ensure probability calculations are consistent."""
    
    def validate_chain(self, df: pd.DataFrame) -> dict:
        """
        Verify point → game → set → match chain holds.
        P(match) should be consistent with P(set) aggregation.
        """
        checks = {}
        
        # 1. Monotonicity: P(match|p1) should increase when p1 wins points
        df_sorted = df.sort_values(['match_id', 'set_no', 'game_no', 'pt_no'])
        df_sorted['p_match_p1_prev'] = df_sorted.groupby('match_id')['p_match_p1'].shift(1)
        df_sorted['p1_won_point'] = (df_sorted['pt_winner_key'] == df_sorted['p1key']).astype(int)
        
        # When p1 wins, p_match should increase (or stay same if already 1.0)
        p1_wins = df_sorted[df_sorted['p1_won_point'] == 1]
        monotonic = (p1_wins['p_match_p1'] >= p1_wins['p_match_p1_prev']).mean()
        checks['monotonicity'] = monotonic
        
        # 2. Complementarity: P(p1) + P(p2) ≈ 1.0
        # [implement]
        
        return checks
```

### 1.3 Add Proper Cross-Validation

**Current**: Single 80/20 split by date
**Better**: Time-series CV with expanding window

```python
from sklearn.model_selection import TimeSeriesSplit

def temporal_cv_split(points_df, n_splits=5):
    """
    Expanding window CV respecting match boundaries.
    Train on progressively more history, test on next period.
    """
    match_dates = points_df.groupby('match_id')['tourney_date'].min().sort_values()
    
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    for train_idx, test_idx in tscv.split(match_dates):
        train_matches = set(match_dates.iloc[train_idx].index)
        test_matches = set(match_dates.iloc[test_idx].index)
        
        train_mask = points_df['match_id'].isin(train_matches)
        test_mask = points_df['match_id'].isin(test_matches)
        
        yield train_mask, test_mask
```

### 1.4 Performance Optimization

**Problem**: Probability calculations could be cached/vectorized better

```python
# Current: Loops over rows to compute probabilities
# Better: Pre-compute lookup tables

def build_probability_lookup_tables():
    """
    Pre-compute game win probabilities for common scenarios.
    Cache results for (p_point, score_a, score_b) tuples.
    """
    p_values = np.linspace(0.3, 0.9, 61)  # 0.01 increments
    score_states = [(a, b) for a in range(5) for b in range(5)]
    
    lookup = {}
    for p in p_values:
        for a, b in score_states:
            lookup[(round(p, 2), a, b)] = game_win_prob_from_points(p, a, b)
    
    return lookup

# Then use interpolation for exact p values
```

---

## Part 2: Feature Engineering for Within-Match Dynamics

### 2.1 Momentum Features (High Priority)

**Why 89% zero-swing?** Model doesn't see recent performance.

```python
class MomentumFeatures:
    """Capture recent in-match performance."""
    
    @staticmethod
    def add_momentum_features(points_df: pd.DataFrame, windows=[5, 10, 20]) -> pd.DataFrame:
        """
        Add rolling win rates for different time windows.
        """
        df = points_df.sort_values(['match_id', 'set_no', 'game_no', 'pt_no']).copy()
        
        for window in windows:
            # Server's recent point win rate
            df[f'srv_win_rate_L{window}'] = (
                df.groupby(['match_id', 'server_key'])['server_won_point']
                  .transform(lambda x: x.rolling(window, min_periods=1).mean())
            )
            
            # Break point conversion rate (last N break points)
            df['is_bp'] = df['is_breakpoint']  # from existing code
            bp_mask = df['is_bp'] == 1
            df[f'bp_conversion_L{window}'] = (
                df[bp_mask].groupby(['match_id', 'returner_key'])['server_won_point']
                  .transform(lambda x: 1 - x.rolling(window, min_periods=1).mean())
            )
        
        return df
```

**Expected Impact**: Swings should increase from 11% to ~30-40% of points

### 2.2 Fatigue & Physical State (Medium Priority)

```python
class PhysicalStateFeatures:
    """Model fatigue and physical pressure."""
    
    @staticmethod
    def add_fatigue_features(points_df: pd.DataFrame) -> pd.DataFrame:
        """
        Track indicators of physical strain.
        """
        df = points_df.copy()
        
        # 1. Rally length (if available in raw data)
        # Longer rallies → more fatigue
        if 'RallyCount' in df.columns:
            df['avg_rally_L10'] = (
                df.groupby('match_id')['RallyCount']
                  .transform(lambda x: x.rolling(10, min_periods=1).mean())
            )
        
        # 2. Points played so far this match (proxy for fatigue)
        df['total_points_played'] = df.groupby('match_id').cumcount()
        
        # 3. Consecutive service games (serving pressure accumulates)
        df['consecutive_service_games'] = (
            df.groupby(['match_id', 'server_key'])['game_no']
              .transform(lambda x: x.diff().fillna(1) == 1)
              .groupby(df['match_id']).cumsum()
        )
        
        # 4. Time since last break (if ElapsedTime available)
        if 'ElapsedTime' in df.columns:
            df['time_since_last_won_game'] = df.groupby(['match_id', 'p1key'])['ElapsedTime'].diff()
        
        return df
```

### 2.3 Contextual Features (High Priority)

**These are critical and currently missing:**

```python
class ContextFeatures:
    """Situational context that affects win probability."""
    
    @staticmethod
    def add_context_features(points_df: pd.DataFrame) -> pd.DataFrame:
        """
        Add features based on match situation.
        """
        df = points_df.copy()
        
        # 1. Score pressure (already have is_breakpoint, expand this)
        df['is_set_point'] = df.apply(lambda row: (
            (row['_gA'] >= 5 and row['_gA'] - row['_gB'] >= 1 and row['p1_pt_in_game'] >= 3)
            # similar logic for p2
        ), axis=1)
        
        df['is_match_point'] = df.apply(lambda row: (
            row['is_set_point'] and row['sets_ahead'] >= 1  # if best_of=3 and setsA=1
        ), axis=1)
        
        # 2. Score deficit (playing from behind)
        df['game_deficit'] = df['_gB'] - df['_gA']
        df['set_deficit'] = df['sets_B'] - df['sets_A']  # need to track sets won
        
        # 3. Must-hold situations
        df['must_hold'] = (
            ((df['game_deficit'] == -1) & (df['_gA'] >= 4)) |  # down a break
            (df['is_set_point'] & (df['set_deficit'] <= 0))    # set point to stay alive
        )
        
        # 4. Serving for set/match
        df['serving_for_set'] = (df['_gA'] == 5) & (df['_gB'] <= 4) & (df['server_key'] == df['p1key'])
        
        # 5. Game phase (early/middle/late set)
        df['total_games_in_set'] = df['_gA'] + df['_gB']
        
        return df
```

### 2.4 Surface & Environmental (Medium Priority)

```python
class SurfaceFeatures:
    """Surface-specific adjustments."""
    
    @staticmethod
    def add_surface_features(points_df: pd.DataFrame, slam_info: pd.DataFrame) -> pd.DataFrame:
        """
        Incorporate surface characteristics.
        """
        # Map slam → surface
        surface_map = {
            'ausopen': 'hard',
            'frenchopen': 'clay',
            'wimbledon': 'grass',
            'usopen': 'hard'
        }
        
        df = points_df.merge(
            slam_info[['slam', 'surface']], 
            left_on='slam', 
            right_on='slam'
        )
        
        # Player-surface interaction
        # E.g., Nadal on clay vs Nadal on grass have different base probs
        df['player_surface_key'] = df['server_key'] + '_' + df['surface']
        
        return df
```

### 2.5 Historical H2H & Form (High Priority)

```python
class HistoricalFeatures:
    """Pre-match and recent form features."""
    
    @staticmethod
    def build_h2h_features(matches_df: pd.DataFrame, points_df: pd.DataFrame) -> pd.DataFrame:
        """
        Add head-to-head record and recent form.
        """
        # 1. H2H record (prior to this match)
        h2h = matches_df.groupby(['p1key', 'p2key', 'tourney_date']).size().reset_index(name='h2h_matches')
        # [implementation details]
        
        # 2. Recent win rate (last 10 matches before this tournament)
        recent_form = matches_df.groupby(['p1key', 'tourney_date']).apply(
            lambda x: x['winner'].rolling(10).mean()
        )
        
        # 3. ELO rating (computed incrementally)
        # [see section 3.2]
        
        return points_df.merge(h2h, on=['match_id'])
```

---

## Part 3: Model Architecture Improvements

### 3.1 Do We Need a More Sophisticated Model?

**Short Answer**: Not immediately, but yes eventually.

**Progression**:

1. **Logistic Regression + Rich Features** (recommended first step)
   - Add all features from Part 2
   - Keep interpretable coefficients
   - Fast to train and iterate
   - Expected improvement: Log loss ~0.66 → ~0.55-0.60

2. **Gradient Boosted Trees** (next step if LR plateaus)
   ```python
   from lightgbm import LGBMClassifier
   
   model = LGBMClassifier(
       n_estimators=500,
       learning_rate=0.05,
       max_depth=6,
       num_leaves=31,
       min_child_samples=100,
   )
   ```
   - Captures non-linear interactions (e.g., momentum × pressure)
   - Handles mixed feature types well
   - Expected improvement: Additional 0.02-0.05 log loss reduction

3. **Recurrent Neural Network** (advanced, for dynamic modeling)
   ```python
   class MatchRNN(nn.Module):
       """Model match as sequence of points."""
       def __init__(self, player_embed_dim=32, hidden_dim=64):
           super().__init__()
           self.player_embed = nn.Embedding(num_players, player_embed_dim)
           self.lstm = nn.LSTM(
               input_size=player_embed_dim*2 + feature_dim,
               hidden_size=hidden_dim,
               num_layers=2,
               dropout=0.2
           )
           self.fc = nn.Linear(hidden_dim, 1)
   ```
   - Learns momentum patterns automatically
   - Computationally expensive
   - Expected improvement: Diminishing returns vs GBT

**Recommendation**: Start with LR + features. Only move to GBT/NN if:
- Log loss improvement >0.03
- Have compute budget
- Need real-time predictions

### 3.2 Player Rating System (Alternative Approach)

**Hybrid Strategy**: Combine pre-match ratings with in-match updates

```python
class EloRatingSystem:
    """
    Maintain dynamic player ratings that update after each match.
    Use as features in point prediction model.
    """
    
    def __init__(self, k_factor=32, initial_rating=1500):
        self.k = k_factor
        self.ratings = defaultdict(lambda: initial_rating)
        self.surface_ratings = defaultdict(lambda: defaultdict(lambda: initial_rating))
    
    def expected_score(self, rating_a, rating_b):
        """P(A beats B) under ELO."""
        return 1.0 / (1.0 + 10**((rating_b - rating_a)/400))
    
    def update_ratings(self, player_a, player_b, result, surface=None):
        """Update after match result (1=A wins, 0=B wins)."""
        ra = self.ratings[player_a]
        rb = self.ratings[player_b]
        
        expected = self.expected_score(ra, rb)
        
        self.ratings[player_a] += self.k * (result - expected)
        self.ratings[player_b] += self.k * ((1-result) - (1-expected))
        
        # Surface-specific ratings
        if surface:
            # [similar update for surface_ratings]
            pass
    
    def get_rating_diff(self, player_a, player_b, surface=None):
        """Feature: rating difference."""
        if surface:
            return self.surface_ratings[player_a][surface] - self.surface_ratings[player_b][surface]
        return self.ratings[player_a] - self.ratings[player_b]
```

**Use in Model**:
```python
# Add as feature
points_df['rating_diff'] = points_df.apply(
    lambda row: elo.get_rating_diff(row['p1key'], row['p2key'], row['surface']),
    axis=1
)
```

### 3.3 Multi-Task Learning (Advanced)

**Idea**: Predict multiple related targets simultaneously

```python
class MultiTaskTennisModel:
    """
    Jointly predict:
    1. Point winner
    2. Game winner (current game)
    3. Set winner (current set)
    4. Match winner
    
    Shared representations improve all tasks.
    """
    
    # Implementation with shared layers + task-specific heads
```

**Benefit**: Lower tasks (point prediction) inform higher tasks (match prediction), and vice versa

---

## Part 4: Evaluation & Calibration

### 4.1 Better Metrics

**Current**: Log loss, Brier, Accuracy
**Add**: 

```python
class TennisMetrics:
    """Domain-specific evaluation metrics."""
    
    @staticmethod
    def calibration_by_situation(y_true, y_pred, situations):
        """
        Check if model is calibrated in different situations.
        E.g., are "70% confidence" predictions actually right 70% of the time
        on break points vs non-break points?
        """
        for situation in situations.unique():
            mask = situations == situation
            # Compute calibration curve
            # [sklearn.calibration.calibration_curve]
    
    @staticmethod
    def swing_accuracy(df):
        """
        Of points that swung >X%, did the right player win them?
        High-leverage point prediction quality.
        """
        high_leverage = df[df['_abs_swing'] > df['_abs_swing'].quantile(0.95)]
        return accuracy_score(
            high_leverage['server_won_point'],
            high_leverage['p_pt_p1'] > 0.5
        )
    
    @staticmethod
    def pre_match_vs_live_accuracy(df):
        """
        Compare pre-match model (only player IDs) vs live model (with in-match features).
        """
        # Measure lift from in-match features
```

### 4.2 Probability Calibration

**Problem**: Raw model outputs may not be well-calibrated

```python
from sklearn.calibration import CalibratedClassifierCV

# Calibrate the model
calibrated_clf = CalibratedClassifierCV(
    base_estimator=clf,
    method='isotonic',  # or 'sigmoid'
    cv=5
)
calibrated_clf.fit(X_train, y_train)
```

---

## Part 5: Recommended Implementation Order

### Phase 1: Foundation (Week 1-2)
1. Refactor into modular codebase
2. Add proper validation & test suite
3. Implement time-series CV
4. Add basic momentum features (L5, L10, L20 win rates)
5. Add context features (break points, set points, deficits)

**Expected Outcome**: Log loss ~0.60, swing rate ~25-35%

### Phase 2: Enrichment (Week 3-4)
1. Add ELO ratings as features
2. Add surface features & player-surface interactions
3. Add fatigue proxies
4. Add H2H features
5. Implement probability lookup tables for speed

**Expected Outcome**: Log loss ~0.55-0.58, swing rate ~35-45%

### Phase 3: Model Upgrade (Week 5-6)
1. Train LightGBM model with full feature set
2. Hyperparameter tuning
3. Ensemble LR + LightGBM
4. Implement calibration
5. Build comprehensive evaluation suite

**Expected Outcome**: Log loss ~0.52-0.55, better calibration

### Phase 4: Advanced (Optional)
1. LSTM/RNN for sequence modeling
2. Multi-task learning
3. Real-time prediction API
4. Betting strategy backtesting

---

## Part 6: Quick Wins (Implement Today)

**Minimal changes for immediate impact:**

```python
# Add these 3 features to existing logistic regression:

# 1. Recent form
points['srv_win_rate_L10'] = (
    points.groupby(['match_id', 'server_key'])['server_won_point']
    .transform(lambda x: x.rolling(10, min_periods=1).mean())
)

# 2. Game deficit
points['game_deficit'] = points['_gB'] - points['_gA']

# 3. Is high pressure
points['high_pressure'] = (
    points['is_breakpoint'] | 
    ((points['_gA'] >= 5) | (points['_gB'] >= 5))
).astype(int)

# Add to design matrix
X_momentum = sparse.csr_matrix(points[['srv_win_rate_L10', 'game_deficit', 'high_pressure']].values)
X_new = sparse.hstack([X, X_momentum], format='csr')

# Retrain
clf.fit(X_new[train_mask], y[train_mask])
```

**Expected Impact**: +5-8% swing rate, -0.02 to -0.04 log loss

---

## Summary Table: Feature Impact Estimates

| Feature Category | Implementation Effort | Expected Log Loss Δ | Expected Swing Rate Δ |
|-----------------|----------------------|--------------------|--------------------|
| Momentum (L5-L20) | Low | -0.03 to -0.05 | +15-20% |
| Context (BP, SP, deficit) | Low | -0.02 to -0.03 | +8-12% |
| ELO Ratings | Medium | -0.02 to -0.04 | +5-8% |
| Surface Features | Medium | -0.01 to -0.02 | +2-4% |
| Fatigue Proxies | Medium | -0.01 to -0.015 | +3-5% |
| H2H Record | Medium | -0.005 to -0.01 | +1-2% |
| **TOTAL (all features)** | **-** | **-0.09 to -0.13** | **+34-51%** |
| GBT Model (vs LR) | High | -0.02 to -0.05 | +3-7% |
| RNN Model | Very High | -0.01 to -0.03 | +2-5% |

**Current**: Log loss = 0.664, Swing rate = 11%
**Target with features**: Log loss = 0.53-0.57, Swing rate = 45-62%

---

## Conclusion

Your code is **solid**, not BS. The main limitation is **features**, not math or model architecture. 

**Priority recommendations:**
1. ✅ Add momentum features (recent win rates)
2. ✅ Add context features (pressure situations)
3. ✅ Implement ELO ratings
4. ⏸️ Keep logistic regression initially
5. 🔄 Upgrade to GBT only after exhausting feature engineering

The current 89% zero-swing issue will resolve naturally once in-match state becomes visible to the model.
