"""
Movie Recommendation System Views
DEMO MODE – Memory-safe (NO similarity matrix)
Works with very large datasets (1M+ rows)
"""

import logging
import threading
from pathlib import Path
from difflib import get_close_matches
from typing import Dict, List, Optional

import pandas as pd

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_http_methods

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Global state
# ------------------------------------------------------------------
_RECOMMENDER = None
_MODEL_LOADING = False
_MODEL_LOAD_PROGRESS = 0
_LOADING_THREAD = None
_LOAD_ERROR = None


# ------------------------------------------------------------------
# Recommender (MEMORY SAFE)
# ------------------------------------------------------------------
class MovieRecommender:
    """
    Memory-safe demo recommender:
    - NO similarity matrix
    - Uses genre + rating filtering
    """

    def __init__(self, progress_callback=None):
        self.metadata = None
        self.title_to_idx = None
        self.config = None
        self._load_models(progress_callback)

    def _load_models(self, progress_callback=None):
        logger.warning("Running in DEMO MODE (memory-safe)")

        if progress_callback:
            progress_callback(10)

        data_path = Path(settings.BASE_DIR) / "static" / "top_2k_movie_data.parquet"
        if not data_path.exists():
            raise FileNotFoundError(f"Demo dataset not found: {data_path}")

        # Load dataset
        self.metadata = pd.read_parquet(data_path)

        if progress_callback:
            progress_callback(60)

        # Build title index
        self.title_to_idx = {
            title: i for i, title in enumerate(self.metadata["title"])
        }

        self.config = {
            "n_movies": len(self.metadata),
            "model_type": "demo",
            "strategy": "genre + rating (memory-safe)"
        }

        if progress_callback:
            progress_callback(100)

        logger.info(
            f"DEMO model loaded safely ({len(self.metadata):,} movies)"
        )

    # --------------------------------------------------------------
    # Helpers
    # --------------------------------------------------------------
    def find_movie(self, title: str) -> Optional[str]:
        matches = get_close_matches(
            title, self.title_to_idx.keys(), n=1, cutoff=0.6
        )
        return matches[0] if matches else None

    def search_movies(self, query: str, n: int = 20) -> List[str]:
        q = query.lower()
        return [
            t for t in self.title_to_idx.keys()
            if q in t.lower()
        ][:n]

    # --------------------------------------------------------------
    # Recommendation logic (NO matrix)
    # --------------------------------------------------------------
    def get_recommendations(self, movie_title: str, n: int = 15) -> Dict:
        matched_title = self.find_movie(movie_title)

        if not matched_title:
            return {
                "error": f"Movie '{movie_title}' not found",
                "suggestions": self.search_movies(movie_title, 5),
            }

        source = self.metadata[self.metadata["title"] == matched_title].iloc[0]

        candidates = self.metadata

        # Genre-based filtering if possible
        if "genres" in self.metadata.columns and pd.notna(source.get("genres")):
            candidates = candidates[
                candidates["genres"] == source["genres"]
            ]

        # Exclude selected movie
        candidates = candidates[candidates["title"] != matched_title]

        # Sort by rating if available
        if "vote_average" in candidates.columns:
            candidates = candidates.sort_values(
                by="vote_average", ascending=False
            )

        recs = candidates.head(n)

        return {
            "query_movie": matched_title,
            "source_movie": {
                "rating": source.get("vote_average", "N/A"),
                "genres": source.get("genres", "N/A"),
            },
            "recommendations": [
                {
                    "title": row["title"],
                    "rating": row.get("vote_average", "N/A"),
                    "genres": row.get("genres", "N/A"),
                }
                for _, row in recs.iterrows()
            ],
        }


# ------------------------------------------------------------------
# Background loader
# ------------------------------------------------------------------
def _load_model_in_background():
    global _RECOMMENDER, _MODEL_LOADING, _MODEL_LOAD_PROGRESS, _LOAD_ERROR

    _MODEL_LOADING = True
    _MODEL_LOAD_PROGRESS = 0
    _LOAD_ERROR = None

    try:
        def progress(p):
            global _MODEL_LOAD_PROGRESS
            _MODEL_LOAD_PROGRESS = p
            logger.info(f"Model loading progress: {p}%")

        _RECOMMENDER = MovieRecommender(progress)
        _MODEL_LOADING = False
        _MODEL_LOAD_PROGRESS = 100
        logger.info("Model loaded successfully")

    except Exception as e:
        _MODEL_LOADING = False
        _LOAD_ERROR = str(e)
        logger.error(f"Failed to load recommender: {e}")


def _start_model_loading():
    global _LOADING_THREAD, _RECOMMENDER, _MODEL_LOADING

    if _RECOMMENDER is None and not _MODEL_LOADING:
        if _LOADING_THREAD is None or not _LOADING_THREAD.is_alive():
            logger.info("Starting model loading in background...")
            _LOADING_THREAD = threading.Thread(
                target=_load_model_in_background,
                daemon=True
            )
            _LOADING_THREAD.start()


def _get_recommender():
    global _RECOMMENDER, _LOAD_ERROR

    if _RECOMMENDER is None:
        _start_model_loading()
        if _LOAD_ERROR:
            raise Exception(_LOAD_ERROR)
        return None

    return _RECOMMENDER


# ------------------------------------------------------------------
# Views
# ------------------------------------------------------------------
@require_http_methods(["GET", "POST"])
def main(request):
    _start_model_loading()
    recommender = _get_recommender()

    if recommender is None:
        return render(request, "recommender/index.html", {
            "all_movie_names": [],
            "total_movies": 0,
            "error_message": "Loading movie database, please wait..."
        })

    titles = list(recommender.title_to_idx.keys())

    if request.method == "GET":
        return render(request, "recommender/index.html", {
            "all_movie_names": titles,
            "total_movies": len(titles),
        })

    movie_name = request.POST.get("movie_name", "").strip()

    if not movie_name:
        return render(request, "recommender/index.html", {
            "all_movie_names": titles,
            "total_movies": len(titles),
            "error_message": "Please enter a movie name",
        })

    result = recommender.get_recommendations(movie_name)

    if "error" in result:
        return render(request, "recommender/index.html", {
            "all_movie_names": titles,
            "total_movies": len(titles),
            "error_message": result["error"],
            "suggestions": result.get("suggestions", []),
        })

    return render(request, "recommender/result.html", {
        "input_movie_name": result["query_movie"],
        "source_movie": result["source_movie"],
        "recommended_movies": result["recommendations"],
    })


@require_http_methods(["GET"])
def search_movies(request):
    query = request.GET.get("q", "").strip()

    if len(query) < 2:
        return JsonResponse({"movies": [], "count": 0})

    recommender = _get_recommender()

    if recommender is None:
        return JsonResponse({
            "movies": [],
            "count": 0,
            "loading": True
        })

    matches = recommender.search_movies(query, n=20)

    return JsonResponse({
        "movies": matches,
        "count": len(matches)
    })


@require_http_methods(["GET"])
def model_status(request):
    if _LOAD_ERROR:
        return JsonResponse({
            "loaded": False,
            "status": "error",
            "error": _LOAD_ERROR
        })

    if _RECOMMENDER:
        return JsonResponse({
            "loaded": True,
            "status": "ready",
            "progress": 100
        })

    if _MODEL_LOADING:
        return JsonResponse({
            "loaded": False,
            "status": "loading",
            "progress": _MODEL_LOAD_PROGRESS
        })

    return JsonResponse({
        "loaded": False,
        "status": "initializing",
        "progress": 0
    })
