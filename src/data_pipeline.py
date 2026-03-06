import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    return df

def clean_data(df):
    df = df.dropna()
    return df

    df = df[df['Balls_left'] >0]
    return df

def save_processed(df, path):
    df.to_csv(path, index=False)

if __name__ == "__main__":
    raw_path = "/Users/apple/Library/Mobile Documents/com~apple~CloudDocs/Desktop/SURE<|>TEST/cricket-win-predictor/data/raw/t20_score_prediction_1st_innings.csv"
    processed_path = "/Users/apple/Library/Mobile Documents/com~apple~CloudDocs/Desktop/SURE<|>TEST/cricket-win-predictor/data/processed/clean_data.csv"

    df = load_data(raw_path)
    df = clean_data(df)

    save_processed(df, processed_path)
    
    print("Data pipeline completed successfully.")