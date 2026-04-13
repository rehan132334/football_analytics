

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor



INJURY_SEVERITY_MAP = {
    "acl tear": 1.00,
    "cruciate ligament tear": 1.00,
    "achilles tendon rupture": 0.98,
    "patellar tendon rupture": 0.97,
    "meniscus tear": 0.80,
    "ankle ligament tear": 0.78,
    "hamstring tear": 0.72,
    "muscle tear": 0.70,
    "groin tear": 0.68,
    "adductor injury": 0.64,
    "calf injury": 0.58,
    "thigh muscle strain": 0.54,
    "hamstring strain": 0.50,
    "groin strain": 0.46,
    "ankle sprain": 0.42,
    "knee sprain": 0.44,
    "hip injury": 0.48,
    "back injury": 0.38,
    "shin injury": 0.34,
    "foot injury": 0.32,
    "concussion": 0.55,
    "fracture": 0.88,
    "dislocation": 0.76,
    "ill": 0.20,
    "virus": 0.20,
    "flu": 0.18,
    "knock": 0.15,
    "muscle fatigue": 0.16,
}


def estimate_severity(injury_name: str) -> float:
  
    name = str(injury_name).strip().lower()

    if name in INJURY_SEVERITY_MAP:
        return INJURY_SEVERITY_MAP[name]

    # Keyword fallback for unseen labels
    if any(k in name for k in ["tear", "rupture", "fracture", "cruciate", "acl"]):
        return 0.85
    if any(k in name for k in ["strain", "sprain", "ligament", "meniscus", "concussion"]):
        return 0.55
    if any(k in name for k in ["pain", "knock", "fatigue", "ill", "virus", "flu"]):
        return 0.20

    return 0.40


def load_and_prepare_data(data_path: str) -> pd.DataFrame:
 
    df = pd.read_csv(data_path, parse_dates=True)
    
    # Convert date columns
    df['From_Date'] = pd.DatetimeIndex(df['From_Date'])
    df['Until_Date'] = pd.DatetimeIndex(df['Until_Date'])
    
    # Process Days_Missed column
    df['Days_Missed'] = df['Days_Missed'].astype(str).str.replace(r'\s*days?$', '', regex=True)
    df['Days_Missed'] = df['Days_Missed'].astype(int)
    
    # Process Games_Missed column
    df['Games_Missed'] = df['Games_Missed'].replace('-', 0)
    df['Games_Missed'] = df['Games_Missed'].astype(int)
    
    return df


def train_injury_prediction_model(df: pd.DataFrame) -> tuple:
  
    # Prepare data for model training
    df_model = df.copy()
    df_model['severity_score'] = df_model['Injury'].apply(estimate_severity)
    
    # Group by player and injury to get frequencies
    df_grouped = df_model.groupby(['Player', 'Injury']).agg({
        'severity_score': 'mean',
        'Games_Missed': 'sum',
        'Days_Missed': 'sum'
    }).reset_index()
    
    df_grouped['injury_freq'] = df_grouped.groupby('Player')['Injury'].transform('size')
    df_grouped['injury_total'] = df_grouped.groupby('Player')['Injury'].transform('count')
    df_grouped['percentage_of_injuries'] = df_grouped['injury_freq'] / df_grouped['injury_total']
    
    # Prepare features and target
    X = df_grouped[['severity_score', 'injury_freq', 'Games_Missed']]
    y = df_grouped['percentage_of_injuries']
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    return model, X.columns.tolist()


def get_player_injury_predictions(
    player_name: str, 
    df: pd.DataFrame,
    model: 'RandomForestRegressor',
    num_simulations: int = 1000
) -> dict:

    # Get player's injury history
    player_data = df[df['Player'] == player_name].copy()
    
    if len(player_data) == 0:
        return {}
    
    # Add severity scores
    player_data['severity_score'] = player_data['Injury'].apply(estimate_severity)
    
    # Prepare injury statistics
    injury_stats = {}
    for injury_type in player_data['Injury'].unique():
        injury_subset = player_data[player_data['Injury'] == injury_type]
        
        injury_stats[injury_type] = {
            'frequency': len(injury_subset),
            'avg_severity': injury_subset['severity_score'].mean(),
            'avg_games_missed': injury_subset['Games_Missed'].mean()
        }
    
    # Run Monte Carlo simulations
    predictions = {}
    for injury_type, stats in injury_stats.items():
        run_predictions = []
        
        for _ in range(num_simulations):
            # Create noisy features for simulation
            severity_score = stats['avg_severity'] + np.random.normal(0, 0.05)
            injury_freq = stats['frequency'] + np.random.normal(0, 0.5)
            games_missed = stats['avg_games_missed'] + np.random.normal(0, 1)
            
            # Predict using model
            features = [[severity_score, injury_freq, games_missed]]
            predicted_pct = model.predict(features)[0]
            run_predictions.append(predicted_pct)
        
        predictions[injury_type] = {
            'predicted_freq': np.mean(run_predictions),
            'std_dev': np.std(run_predictions),
            'min': np.min(run_predictions),
            'max': np.max(run_predictions)
        }
    
    return predictions




def get_injury_impact_on_rating(
    player_name: str,
    current_overall_rating: float,
    data_path: str = r"C:\Users\Rehan Ahmed\player_prediction\player_overall_analysis\la_liga_injuries.csv",
    num_simulations: int = 1000
) -> dict:
  
    

    # Load and prepare data
    df = load_and_prepare_data(data_path)
    
    # Train model
    model, feature_cols = train_injury_prediction_model(df)
    
    # Get player's injury data
    player_injuries = df[df['Player'] == player_name].copy()
    
    # Handle case where player has no injury history
    if len(player_injuries) == 0:
        return {
            'player_name': player_name,
            'current_rating': current_overall_rating,
            'injury_impact_percentage': 0.0,
            'adjusted_rating': current_overall_rating,
            'injury_count': 0,
            'avg_severity_score': 0.0,
            'summary': f"No injury history found for {player_name}",
            'injury_details': {},
            'future_predictions': {}
        }
    
    # Calculate injury metrics
    player_injuries['severity_score'] = player_injuries['Injury'].apply(estimate_severity)
    
    injury_details = {}
    total_injury_count = len(player_injuries)
    
    for injury_type in player_injuries['Injury'].unique():
        injury_subset = player_injuries[player_injuries['Injury'] == injury_type]
        count = len(injury_subset)
        avg_severity = injury_subset['severity_score'].mean()
        games_missed = injury_subset['Games_Missed'].sum()
        days_missed = injury_subset['Days_Missed'].sum()
        
        injury_details[injury_type] = {
            'occurrence_count': int(count),
            'average_severity': round(avg_severity, 3),
            'total_games_missed': int(games_missed),
            'total_days_missed': int(days_missed),
        }
    
    # Calculate overall injury impact percentage (0-30% reduction)
    avg_severity = player_injuries['severity_score'].mean()
    
    # Impact formula: (injury_frequency * weight1) + (avg_severity * weight2)
    injury_impact_percentage = min(
        (total_injury_count * 0.05) + (avg_severity * 15),
        30.0  # Cap at 30% maximum reduction
    )
    
    # Calculate adjusted rating
    rating_reduction = (current_overall_rating * injury_impact_percentage) / 100
    adjusted_rating = current_overall_rating - rating_reduction
    
    # Create summary
    severity_level = "Minor" if avg_severity < 0.4 else "Moderate" if avg_severity < 0.7 else "Severe"
    summary = (
        f"{player_name} has {total_injury_count} recorded injuries ({severity_level} average severity). "
        f"Injury history suggests a {injury_impact_percentage:.1f}% reduction in overall rating. "
        f"Original rating: {current_overall_rating:.1f} → Adjusted rating: {adjusted_rating:.1f}"
    )
    
    # Get future injury predictions
    future_predictions = get_player_injury_predictions(player_name, df, model, num_simulations)
    
    return {
        'player_name': player_name,
        'current_rating': current_overall_rating,
        'injury_impact_percentage': round(-injury_impact_percentage, 2),  # Negative because it reduces
        'adjusted_rating': round(adjusted_rating, 2),
        'injury_count': total_injury_count,
        'avg_severity_score': round(avg_severity, 3),
        'summary': summary,
        'injury_details': injury_details,
        'future_predictions': future_predictions
    }




def get_injury_report(
    player_name: str,
    data_path: str = r"C:\Users\Rehan Ahmed\player_prediction\player_overall_analysis\la_liga_injuries.csv"
) -> pd.DataFrame:

    df = load_and_prepare_data(data_path)
    
    player_data = df[df['Player'] == player_name].copy()
    player_data['severity_score'] = player_data['Injury'].apply(estimate_severity)
    
    return player_data[['Player', 'Team', 'Season', 'Injury', 'From_Date', 'Until_Date', 'Games_Missed', 'Days_Missed', 'severity_score']]


if __name__ == "__main__":
    # Example usage when running file directly
    result = get_injury_impact_on_rating(
        player_name="Thibaut Courtois",
        current_overall_rating=85.0
    )
    
    print("\n" + "="*80)
    print("INJURY IMPACT ANALYSIS REPORT")
    print("="*80)
    print(result['summary'])
    print(f"\nInjury Details:")
    for injury, details in result['injury_details'].items():
        print(f"  {injury}: {details['occurrence_count']} occurrence(s), Severity: {details['average_severity']}")
    print("="*80)



