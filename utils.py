import pandas as pd
import joblib

@joblib.Memory("cache_dir", verbose=0).cache
def load_assets():
    """Loads the model pipeline and airline list with basic caching."""
    model = joblib.load('model_pipeline.pkl')
    airlines = joblib.load('airlines_list.pkl')
    return model, airlines

def predict_all_airlines(user_input_dict, model, airlines):
    """
    Takes user inputs, creates a dataframe for ALL airlines, 
    and predicts prices simultaneously.
    """
    # Create a base dataframe repeated for the number of airlines
    input_df = pd.DataFrame([user_input_dict] * len(airlines))
    
    # Override the 'airline' column to test all airlines
    input_df['airline'] = airlines
    
    # Predict
    predictions = model.predict(input_df)
    
    # Format results
    results_df = pd.DataFrame({
        'Airline': airlines,
        'Predicted Price (₹)': predictions
    })
    
    # Sort cheapest first
    results_df = results_df.sort_values(by='Predicted Price (₹)').reset_index(drop=True)
    return results_df