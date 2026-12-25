# main.py
from pathlib import Path

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

DATA_PATH = Path(__file__).with_name("movies.csv")


class MovieRecommender:
    def __init__(self, dataset_path=DATA_PATH):
        if not Path(dataset_path).exists():
            raise FileNotFoundError(f"Dataset not found at {dataset_path}")
        df = pd.read_csv(dataset_path, low_memory=False)

        # Drop fragments of broken CSV rows and the empty spill-over columns
        valid = pd.to_numeric(df["index"], errors="coerce").notna() & df["title"].notna()
        cols = ["title", "overview", "genres", "release_date", "vote_average",
                "vote_count", "popularity"]
        df = df.loc[valid, cols].reset_index(drop=True)
        df[["overview", "genres"]] = df[["overview", "genres"]].fillna("")
        for col in ["vote_average", "vote_count", "popularity"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        df["year"] = pd.to_datetime(df["release_date"], format="%m/%d/%Y", errors="coerce").dt.year

        # Unique display name: repeated titles get their year, e.g. "Batman (1966)"
        repeated = df["title"].duplicated(keep=False)
        df["name"] = df["title"].where(
            ~repeated, df["title"] + " (" + df["year"].astype("Int64").astype(str) + ")")
        self.movies = df
        self.matrix = TfidfVectorizer(stop_words="english").fit_transform(df["overview"])

    def find(self, title: str) -> int:
        """Case-insensitive lookup. A repeated title resolves to the most voted film."""
        key = title.strip().casefold()
        for col in ["name", "title"]:
            hits = self.movies[self.movies[col].str.casefold() == key]
            if not hits.empty:
                return int(hits["vote_count"].idxmax())
        raise HTTPException(404, f"Movie '{title}' not found in dataset")

    def recommend(self, titles: list[str], top_n: int) -> list[dict]:
        """Rank films by similarity to the average of the given films."""
        seen = [self.find(t) for t in titles]
        profile = self.matrix[seen].mean(axis=0).A
        scores = pd.Series(linear_kernel(profile, self.matrix)[0]).drop(seen)
        norm = float((profile ** 2).sum()) ** 0.5
        if norm == 0:
            raise HTTPException(422, "No description available to compare for this movie")
        top = scores.sort_values(ascending=False).head(top_n) / norm

        results = []
        for i, score in top.items():
            row = self.movies.loc[i]
            results.append({
                "title": row["name"],
                "similarity": round(float(score), 4),
                "genres": row["genres"],
                "year": None if pd.isna(row["year"]) else int(row["year"]),
                "rating": float(row["vote_average"]),
                "votes": int(row["vote_count"]),
            })
        return results


app = FastAPI(title="Movie Recommendation System",
              description="Content-based Movie Recommender API", version="1.1")
recommender = MovieRecommender()


def respond(titles, top_n):
    details = recommender.recommend(titles, top_n)
    return {"recommendations": [d["title"] for d in details], "details": details}


@app.get("/")
def root():
    return {"message": "Movie Recommendation API is running. Open /docs to try it."}


@app.get("/titles")
def titles():
    return sorted(recommender.movies["name"])


@app.get("/recommend")
def recommend(title: str = Query(..., description="Movie title, e.g. Avatar"),
              top_n: int = Query(5, ge=1, le=20)):
    return {"input_movie": title, **respond([title], top_n)}


@app.get("/recommend/recent")
def recommend_recent(titles: list[str] = Query(..., description="Recently viewed movies"),
                     top_n: int = Query(5, ge=1, le=20)):
    return {"input_movies": titles, **respond(titles, top_n)}


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
