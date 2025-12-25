import pandas as pd
import numpy as np


def load_data(filepath):
    """Load movie metadata from CSV file."""
    df = pd.read_csv(filepath, low_memory=False)
    return df


def get_ratings(df):
    """Extract ratings from the dataframe."""
    return df["vote_average"].values


def check_nan_values(ratings):
    """Check for NaN values in ratings array."""
    has_nan = np.isnan(ratings).any()
    nan_count = np.isnan(ratings).sum()
    print(f"Has NaN values: {has_nan}")
    print(f"Number of NaN values: {nan_count}")
    return has_nan, nan_count


def clean_ratings(ratings):
    """Remove NaN values from ratings array."""
    mask = ~np.isnan(ratings)
    clean_ratings = ratings[mask]
    print(f"Original length: {len(ratings)}, Clean length: {len(clean_ratings)}")
    return clean_ratings


def calculate_statistics(ratings):
    """Calculate mean, standard deviation, and median of ratings."""
    mean = ratings.mean()
    std = ratings.std()
    median = np.median(ratings)
    return mean, std, median


def filter_high_ratings(ratings, threshold=4):
    """Filter movies with ratings above a threshold."""
    mask = ratings > threshold
    filtered = ratings[mask]
    print(f"Ratings > {threshold}: {len(filtered)} movies")
    return filtered


def filter_by_year_numpy(df, year):
    """Filter movies by year using NumPy."""
    dates = pd.to_datetime(df["release_date"], errors="coerce")
    years = dates.dt.year.values

    ratings = get_ratings(df)

    mask = years == year
    return ratings[mask]


def clean_dataframe(df):
    """Clean dataframe by handling missing values."""
    df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce")
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")

    df_clean = df.dropna(subset=["vote_average"])
    return df_clean


def sort_movies_by_rating(df):
    """Sort movies based on rating."""
    return df.sort_values(by="vote_average", ascending=False)


def filter_movies_by_genre(df, genre):
    """Filter movies by genre."""
    return df[df["genres"].str.contains(genre, na=False)]


def average_rating_by_year(df):
    """Calculate average rating per year."""
    df["year"] = df["release_date"].dt.year
    return df.groupby("year")["vote_average"].mean()


def average_rating_by_genre(df, genre):
    """Calculate average rating for a specific genre."""
    genre_df = filter_movies_by_genre(df, genre)
    return genre_df["vote_average"].mean()



def main():
    """Main function to orchestrate the analysis."""
    # Load data
    filepath = r"d:\movie_analyzer\movies_metadata.csv"
    df = load_data(filepath)
    
    # Get ratings
    ratings = get_ratings(df)
    
    # Check for NaN values
    check_nan_values(ratings)
    
    # Clean ratings
    clean_ratings_array = clean_ratings(ratings)
    
    # Calculate statistics
    mean, std, median = calculate_statistics(clean_ratings_array)
    print(f"Mean: {mean}, Standard Deviation: {std}, Median: {median}")


if __name__ == "__main__":
    main()
