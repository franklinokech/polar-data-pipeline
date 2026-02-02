import polars as pl
import json
from typing import Dict

# -----------------------------
# Step 0: Utility functions
# -----------------------------
def read_category_mappings(path: str) -> Dict[int, str]:
    """Load and parse YouTube category mappings from JSON."""
    with open(path, "r") as f:
        categories = json.load(f)
    return {int(c["id"]): c["snippet"]["title"] for c in categories["items"]}


# -----------------------------
# Step 1: Load data
# -----------------------------
def load_data(videos_path: str, categories_path: str):
    id_to_category = read_category_mappings(categories_path)
    df = pl.read_csv(videos_path)
    return df, id_to_category


# -----------------------------
# Step 2: Parse dates
# -----------------------------
def parse_dates(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns([
        pl.col("trending_date").str.to_datetime("%y.%d.%m").alias("trending_date_dt"),
        pl.col("publish_time").str.to_datetime("%Y-%m-%dT%H:%M:%S%.fZ").alias("publish_time_dt"),
    ])


# -----------------------------
# Step 3: Add category names
# -----------------------------
def add_categories(df: pl.DataFrame, id_to_category: Dict[int, str]) -> pl.DataFrame:
    return df.with_columns([
        pl.col("category_id").replace_strict(id_to_category, default="Unknown").alias("category")
    ])


# -----------------------------
# Step 4: Compute engagement metrics
# -----------------------------
def compute_engagement_metrics(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns([
        (pl.col("likes") / pl.col("dislikes").replace(0, None)).alias("likes_to_dislikes"),
        (pl.col("likes") / pl.col("views")).alias("likes_to_views"),
        (pl.col("comment_count") / pl.col("views")).alias("comments_to_views"),
    ])


# -----------------------------
# Step 5: Compute temporal metrics
# -----------------------------
def compute_temporal_metrics(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns([
        (pl.col("trending_date_dt") - pl.col("publish_time_dt"))
        .dt.total_days()
        .alias("days_to_trending"),
        pl.col("trending_date_dt").dt.weekday().alias("trending_weekday")
    ])


# -----------------------------
# Step 6: Aggregate per video
# -----------------------------
def aggregate_videos(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.group_by("video_id")
        .agg([
            (pl.col("trending_date_dt").max() - pl.col("trending_date_dt").min())
            .dt.total_days()
            .alias("days_in_trending"),
            pl.col("views").first().alias("initial_views"),
            pl.col("likes").first().alias("initial_likes"),
            pl.col("category").first().alias("category"),
            pl.col("days_to_trending").min().alias("min_days_to_trend"),
            pl.col("likes_to_dislikes").mean().alias("avg_likes_ratio"),
            pl.len().alias("trending_appearances")
        ])
        .sort("days_in_trending", descending=True)
    )


# -----------------------------
# Main pipeline
# -----------------------------
def main():
    # Paths
    videos_path = "/home/birkoff/Projects/2026/Personal/polar-data-pipeline/data/youtube/GBvideos.csv"
    categories_path = "/home/birkoff/Projects/2026/Personal/polar-data-pipeline/data/youtube/GB_category_id.json"

    # Run pipeline
    df, id_to_category = load_data(videos_path, categories_path)
    df = parse_dates(df)
    df = add_categories(df, id_to_category)
    df = compute_engagement_metrics(df)
    df = compute_temporal_metrics(df)
    target = aggregate_videos(df)

    # Outputs
    print(f"Processed {len(target)} unique trending videos")
    print(f"Dataset shape: {target.shape}")
    print("\nTop 5 videos by days in trending:")
    print(target.head())


if __name__ == "__main__":
    main()
