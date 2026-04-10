import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor

def train_and_save():
    print("Loading REAL dataset...")
    # 1. Load your actual CSV
    df = pd.read_csv("airlines_flights_data.csv")
    
    # 2. Clean data
    df.drop(columns=['flight', 'index'], inplace=True, errors='ignore')
    
    # 3. Select features
    features_to_use = [
        'airline', 'source_city', 'destination_city', 
        'stops', 'class', 'duration', 'days_left'
    ]
    
    X = df[features_to_use]
    y = df['price']
    
    # Extract unique airlines directly from your data for the UI dropdown
    airlines = X['airline'].unique().tolist()
    
    # 4. Feature configurations
    cat_cols = ['airline', 'source_city', 'destination_city', 'stops', 'class']
    num_cols = ['duration', 'days_left']
    
    print("Building pipeline...")
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_cols)
        ])
    
    # 5. Using your optimized Random Forest parameters
    model_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(
            n_estimators=200, 
            max_depth=15, 
            min_samples_split=5, 
            n_jobs=-1, 
            random_state=42
        ))
    ])
    
    print(f"Training model on {len(df)} rows of real data... (This might take a minute)")
    model_pipeline.fit(X, y)
    
    print("Saving model and metadata...")
    joblib.dump(model_pipeline, 'model_pipeline.pkl')
    joblib.dump(airlines, 'airlines_list.pkl')
    print("✅ Model trained on real data and saved successfully!")

if __name__ == "__main__":
    train_and_save()