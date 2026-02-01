"""
Player name canonicalization to fix misspellings and variations.
"""

import re
from typing import Dict
import pandas as pd


def canonicalize_player_name(name: str) -> str:
    """
    Standardize player name to canonical form.
    
    Handles:
    - "John Isner" vs "J. Isner" vs "J Isner"
    - Extra whitespace
    - Accents (optional)
    
    Parameters
    ----------
    name : str
        Raw player name
        
    Returns
    -------
    str
        Canonicalized name
    """
    if pd.isna(name):
        return name
    
    name = str(name).strip()
    
    # Remove extra whitespace
    name = re.sub(r'\s+', ' ', name)
    
    # Expand common abbreviations
    # "J. Isner" -> "J Isner"
    name = name.replace('.', '')
    
    # Titlecase
    name = name.title()
    
    return name


def build_name_mapping(
    names: pd.Series,
    similarity_threshold: float = 0.8
) -> Dict[str, str]:
    """
    Build mapping from variations to canonical names.
    
    Uses fuzzy matching to identify likely duplicates.
    
    Parameters
    ----------
    names : pd.Series
        All player names in dataset
    similarity_threshold : float
        Similarity threshold for matching (0-1)
        
    Returns
    -------
    Dict[str, str]
        Mapping from variation to canonical name
    """
    from difflib import SequenceMatcher
    
    unique_names = names.dropna().unique()
    canonical = {}
    
    # Group by last name
    last_name_groups = {}
    for name in unique_names:
        parts = name.split()
        if len(parts) >= 2:
            last_name = parts[-1]
            if last_name not in last_name_groups:
                last_name_groups[last_name] = []
            last_name_groups[last_name].append(name)
    
    # Within each last name group, find duplicates
    for last_name, group in last_name_groups.items():
        if len(group) == 1:
            continue
        
        # Sort by length (prefer full names)
        group_sorted = sorted(group, key=len, reverse=True)
        
        for i, name1 in enumerate(group_sorted):
            for name2 in group_sorted[i+1:]:
                # Check similarity
                similarity = SequenceMatcher(None, name1.lower(), name2.lower()).ratio()
                
                if similarity >= similarity_threshold:
                    # Map shorter to longer (assume longer is more complete)
                    canonical[name2] = name1
    
    return canonical


def apply_name_mapping(
    points: pd.DataFrame,
    mapping: Dict[str, str]
) -> pd.DataFrame:
    """
    Apply name canonicalization to points dataframe.
    
    Parameters
    ----------
    points : pd.DataFrame
        Points with player1, player2, server_key, returner_key
    mapping : Dict[str, str]
        Name variations to canonical mapping
        
    Returns
    -------
    pd.DataFrame
        Points with canonicalized names
    """
    df = points.copy()
    
    # Apply to all name columns
    for col in ['player1', 'player2', 'server_key', 'returner_key', 'p1key', 'p2key']:
        if col in df.columns:
            df[col] = df[col].map(lambda x: mapping.get(x, x) if pd.notna(x) else x)
    
    return df


def auto_fix_player_names(points: pd.DataFrame) -> pd.DataFrame:
    """
    Automatically detect and fix player name variations.
    
    Parameters
    ----------
    points : pd.DataFrame
        Points with player name columns
        
    Returns
    -------
    pd.DataFrame
        Points with fixed names
    """
    # Collect all player names
    all_names = pd.concat([
        points.get('player1', pd.Series()),
        points.get('player2', pd.Series()),
        points.get('server_key', pd.Series()),
        points.get('returner_key', pd.Series()),
    ]).dropna().unique()
    
    print(f"Found {len(all_names)} unique player name variations")
    
    # Build mapping
    mapping = build_name_mapping(pd.Series(all_names))
    
    if mapping:
        print(f"Identified {len(mapping)} likely duplicates:")
        for variant, canonical in list(mapping.items())[:10]:
            print(f"  {variant} -> {canonical}")
        if len(mapping) > 10:
            print(f"  ... and {len(mapping) - 10} more")
        
        # Apply mapping
        points = apply_name_mapping(points, mapping)
        
        final_names = pd.concat([
            points.get('player1', pd.Series()),
            points.get('player2', pd.Series()),
        ]).dropna().unique()
        
        print(f"After canonicalization: {len(final_names)} unique players")
    else:
        print("No duplicates found")
    
    return points


# Manual overrides for known issues
MANUAL_NAME_FIXES = {
    # Common variations
    "S Errani": "Sara Errani",
    "S. Errani": "Sara Errani",
    "M Raonic": "Milos Raonic",
    "M. Raonic": "Milos Raonic",
    "J. Isner": "John Isner",
    "J Isner": "John Isner",
    "I. Karlovic": "Ivo Karlovic",
    "I Karlovic": "Ivo Karlovic",
    "N Kyrgios": "Nick Kyrgios",
    "N. Kyrgios": "Nick Kyrgios",
    
    # Add more as you find them
}


def apply_manual_fixes(points: pd.DataFrame) -> pd.DataFrame:
    """
    Apply manual name fixes for known issues.
    
    Parameters
    ----------
    points : pd.DataFrame
        Points data
        
    Returns
    -------
    pd.DataFrame
        Points with manual fixes applied
    """
    return apply_name_mapping(points, MANUAL_NAME_FIXES)
