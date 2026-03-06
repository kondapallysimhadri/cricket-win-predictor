import pandas as pd


def create_features(df):

    TOTAL_BALLS = 120

    # Create required columns
    df["runs_left"] = df["final_score"] - df["runs_till_now"]

    df["balls_left"] = TOTAL_BALLS - df["balls_played"]

    df["wickets_left"] = 10 - df["wickets_till_now"]

    # Current Run Rate
    df["crr"] = df["runs_till_now"] / (df["balls_played"] / 6)

    # Required Run Rate
    df["rrr"] = df["runs_left"] / (df["balls_left"] / 6)

    df["crr"] = df["crr"].fillna(0)
    df["rrr"] = df["rrr"].fillna(0)

    # Extra features
    df["run_rate_diff"] = df["rrr"] - df["crr"]

    df["pressure"] = df["runs_left"] / df["balls_left"]

    feature_columns = [
        "runs_left",
        "balls_left",
        "wickets_left",
        "crr",
        "rrr",
        "run_rate_diff",
        "pressure",
    ]

    features = df[feature_columns]

    # For now we use final_score prediction
    target = df["final_score"]

    return features, target


if __name__ == "__main__":

    df = pd.read_csv("data/processed/clean_data.csv")

    X, y = create_features(df)

    X.to_csv("data/processed/features.csv", index=False)

    y.to_csv("data/processed/target.csv", index=False)

    print("Features and target saved successfully.")
