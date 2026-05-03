"""
agents/explanation_agent.py
────────────────────────────
Explanation Agent — natural language justifications for recommendations.

Generates explanations without a separate model. The transparency comes
directly from the Fusion Agent's attention weights and the CB Agent's
Tag Genome scores. No additional training required.

For each recommended item, the agent:
  1. Computes the relative contribution of each agent (from fusion weights)
  2. Identifies the dominant driver
  3. Retrieves the top-3 matching tags from the Tag Genome for that item
  4. Assembles a plain-English explanation

Example outputs:
  CF dominant:
    "Recommended because users with similar taste also gave this 4.7★ on average."

  CB dominant:
    "Matches your taste for 'atmospheric', 'mind-bending', and 'thought-provoking' films."

  Temporal dominant:
    "Based on your recent preference for psychological thrillers (last 3 months)."

  Trending dominant:
    "Gaining strong traction among users who share your taste in Sci-Fi (2.4× usual activity)."
"""

import numpy as np
from typing import List, Dict, Optional


class ExplanationAgent:
    """Generates natural language recommendation justifications."""

    def __init__(self, tag_labels: List[str] = None,
                 genre_names: List[str] = None):
        """
        Parameters
        ----------
        tag_labels  : list of tag description strings (from genome-tags.csv)
        genre_names : list of genre name strings (from movies.csv encoding)
        """
        self.tag_labels  = tag_labels or []
        self.genre_names = genre_names or []

    # ──────────────────────────────────────────────────────────
    # Public interface
    # ──────────────────────────────────────────────────────────

    def explain(self, user_idx: int, item_idx: int,
                fusion_weights: Dict[str, float],
                cb_agent,
                trending_agent,
                movie_title: str = "This item",
                n_tags: int = 3) -> str:
        """
        Generate a natural language explanation for a single recommendation.

        Parameters
        ----------
        user_idx        : int
        item_idx        : int
        fusion_weights  : dict from FusionAgent.get_weights()
        cb_agent        : fitted CBAgent instance
        trending_agent  : fitted TrendingAgent instance
        movie_title     : str  displayed title
        n_tags          : int  number of tags to include in CB explanation

        Returns
        -------
        str  human-readable explanation
        """
        dominant = max(fusion_weights, key=fusion_weights.get)
        w_pct    = {k: round(v * 100) for k, v in fusion_weights.items()}

        if dominant == "cf":
            return self._cf_explanation(movie_title, w_pct)

        elif dominant == "cb":
            top_tags = cb_agent.top_item_tags(item_idx, n=n_tags,
                                              tag_labels=self.tag_labels)
            return self._cb_explanation(movie_title, top_tags, w_pct)

        elif dominant == "temporal":
            return self._temporal_explanation(movie_title, w_pct)

        elif dominant == "trending":
            trend_score  = trending_agent.get_trend_score(item_idx)
            top_genre    = self._top_genre_for_item(item_idx, trending_agent)
            return self._trending_explanation(movie_title, trend_score,
                                              top_genre, w_pct)

        return f"{movie_title} was recommended by the AMARS system."

    def explain_batch(self, user_idx: int, item_indices: List[int],
                      fusion_weights: Dict[str, float],
                      cb_agent, trending_agent,
                      item_id_to_title: Dict[int, str] = None,
                      n_tags: int = 3) -> List[Dict]:
        """
        Generate explanations for a list of recommended items.

        Returns
        -------
        List of dicts: { 'item_idx', 'title', 'explanation', 'weights' }
        """
        results = []
        for item_idx in item_indices:
            title = (item_id_to_title or {}).get(item_idx, f"Item {item_idx}")
            exp   = self.explain(user_idx, item_idx, fusion_weights,
                                 cb_agent, trending_agent,
                                 movie_title=title, n_tags=n_tags)
            results.append({
                "item_idx":    item_idx,
                "title":       title,
                "explanation": exp,
                "weights":     {k: f"{v*100:.0f}%" for k, v in fusion_weights.items()},
            })
        return results

    # ──────────────────────────────────────────────────────────
    # Explanation templates
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def _cf_explanation(title: str, w_pct: dict) -> str:
        return (
            f"Recommended because users who share your rating history "
            f"also rated '{title}' highly "
            f"(Collaborative signal: {w_pct.get('cf', 0)}%)."
        )

    @staticmethod
    def _cb_explanation(title: str, top_tags: List[str], w_pct: dict) -> str:
        if top_tags:
            tag_str = ", ".join(f"'{t}'" for t in top_tags)
            return (
                f"'{title}' matches your taste profile "
                f"— strong affinity for {tag_str} "
                f"(Content signal: {w_pct.get('cb', 0)}%)."
            )
        return (
            f"'{title}' aligns with your content preferences "
            f"(Content signal: {w_pct.get('cb', 0)}%)."
        )

    @staticmethod
    def _temporal_explanation(title: str, w_pct: dict) -> str:
        return (
            f"'{title}' fits your recent taste evolution — "
            f"recommended based on your activity over the last three months "
            f"(Temporal signal: {w_pct.get('temporal', 0)}%)."
        )

    @staticmethod
    def _trending_explanation(title: str, trend_score: float,
                               genre: str, w_pct: dict) -> str:
        genre_str = f" among {genre} fans" if genre else ""
        return (
            f"'{title}' is gaining strong traction{genre_str} "
            f"({trend_score:.1f}× usual activity) "
            f"(Trending signal: {w_pct.get('trending', 0)}%)."
        )

    # ──────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────

    def _top_genre_for_item(self, item_idx: int, trending_agent) -> Optional[str]:
        """Return the highest-weight genre name for an item."""
        if not self.genre_names or trending_agent.genre_matrix is None:
            return None
        if item_idx >= trending_agent.genre_matrix.shape[0]:
            return None
        genre_vec = trending_agent.genre_matrix[item_idx]
        top_idx   = int(np.argmax(genre_vec))
        if top_idx < len(self.genre_names) and genre_vec[top_idx] > 0:
            return self.genre_names[top_idx]
        return None
