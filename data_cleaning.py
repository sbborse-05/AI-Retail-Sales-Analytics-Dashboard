import pandas as pd

def clean_data(file):

    df = pd.read_csv(file)

    original_rows = len(df)

    duplicates = df.duplicated().sum()
    df = df.drop_duplicates()

    missing_values = df.isnull().sum().sum()

    df["price"].fillna(df["price"].mean(), inplace=True)

    quality_score = 100 - ((duplicates + missing_values)/original_rows)*100

    return df
