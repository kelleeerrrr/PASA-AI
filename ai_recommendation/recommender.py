"""
Content-Based Item Recommender for PASA.
Uses TF-IDF vectorization and cosine similarity to recommend items based on text content.
"""

import re
import time
from typing import List, Optional, Tuple
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ai_recommendation.data_loader import Item, ListingType, ItemStatus


@dataclass
class Recommendation:
    """Represents a recommended item with its similarity score."""
    item: Item
    similarity_score: float
    rank: int


class ItemRecommender:
    """
    Content-based item recommender using TF-IDF and cosine similarity.
    
    Algorithm:
    1. Preprocess text (cleaning, normalization)
    2. Create TF-IDF vectors from item titles and descriptions
    3. Compute cosine similarity between user preferences and items
    4. Rank and return recommendations
    """

    def __init__(self, items: List[Item]):
        """
        Initialize the recommender with marketplace items.
        
        Args:
            items: List of available marketplace items
        """
        self.items = items
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.item_vectors: Optional[np.ndarray] = None
        self._build_index()

    def _preprocess_text(self, text: str) -> str:
        """
        Clean and normalize text for TF-IDF processing.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned, normalized text
        """
        # Convert to lowercase
        text = text.lower()
        # Remove special characters but keep alphanumeric and spaces
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _build_index(self) -> None:
        """
        Build TF-IDF index from all active items.
        Only processes items with active status and non-empty descriptions.
        """
        # Filter active items with content
        active_items = [
            item for item in self.items 
            if item.status == ItemStatus.ACTIVE and item.get_combined_text().strip()
        ]
        
        if not active_items:
            self.vectorizer = None
            self.item_vectors = None
            return

        # Preprocess and combine text
        texts = [self._preprocess_text(item.get_combined_text()) for item in active_items]
        
        # Create TF-IDF vectors
        # Use n-grams (1-2) to capture both single words and phrases
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,  # Include terms that appear in at least 1 document
            max_df=0.95,  # Exclude terms that appear in more than 95% of documents
            stop_words='english'  # Remove common English stop words
        )
        
        self.item_vectors = self.vectorizer.fit_transform(texts)
        
        # Store mapping from vector index to item
        self._active_items = active_items

    def recommend(
        self,
        user_interest: str,
        user_course: Optional[str] = None,
        user_year: Optional[str] = None,
        user_id: Optional[str] = None,
        preferred_type: Optional[ListingType] = None,
        top_k: int = 10,
        category_boost: bool = True,
        course_boost: bool = True,
        exclude_item_ids: Optional[List[str]] = None
    ) -> Tuple[List[Recommendation], float]:
        """
        Generate recommendations based on user interest and profile.
        
        Args:
            user_interest: Text describing what the user is looking for
            user_course: User's course (e.g., "BSCS", "BSIT")
            user_year: User's year level (e.g., "1st year")
            user_id: User's ID to exclude their own items
            preferred_type: Preferred listing type (sell/swap/free)
            top_k: Number of recommendations to return
            category_boost: Whether to boost items matching interest category
            course_boost: Whether to boost items matching user's course
            exclude_item_ids: List of item IDs to exclude from recommendations
            
        Returns:
            Tuple of (list of recommendations, execution time in seconds)
        """
        start_time = time.time()
        
        if self.vectorizer is None or self.item_vectors is None:
            return [], time.time() - start_time

        if exclude_item_ids is None:
            exclude_item_ids = []

        # Preprocess user interest
        user_text = self._preprocess_text(user_interest)
        
        # Transform user interest to TF-IDF vector
        user_vector = self.vectorizer.transform([user_text])
        
        # Compute cosine similarity with all items
        similarities = cosine_similarity(user_vector, self.item_vectors).flatten()
        
        # Create list of (item, similarity_score)
        candidates = []
        for idx, similarity in enumerate(similarities):
            item = self._active_items[idx]
            
            # Exclude user's own items
            if user_id and item.owner_id == user_id:
                continue
            
            # Exclude specific item IDs
            if item.id in exclude_item_ids:
                continue
            
            # Filter by preferred type if specified
            if preferred_type and item.type != preferred_type:
                continue
            
            # Apply categorical boosts
            # Use small additive boosts to avoid overwhelming textual similarity
            boosted_score = similarity
            
            if category_boost:
                # Boost if category matches keywords in user interest
                if item.category.lower() in user_text:
                    boosted_score += 0.01  # Small boost for category match
            
            if course_boost and user_course:
                # Boost if course matches
                if item.course.lower() == user_course.lower() or item.course == "All courses":
                    boosted_score += 0.005  # Small boost for course match
            
            if course_boost and user_year:
                # Boost if year matches
                if item.year == user_year:
                    boosted_score += 0.002  # Small boost for year match
            
            candidates.append((item, boosted_score))
        
        # Sort by similarity score (descending)
        candidates.sort(key=lambda x: x[1], reverse=True)
        
        # Filter out items with zero or negative similarity
        candidates = [(item, score) for item, score in candidates if score > 0]
        
        # Fallback: if no candidates after filtering, return eligible items
        if not candidates:
            # Return items that pass filters but have no text match
            fallback_candidates = []
            for item in self._active_items:
                # Apply same exclusions
                if user_id and item.owner_id == user_id:
                    continue
                if item.id in exclude_item_ids:
                    continue
                if preferred_type and item.type != preferred_type:
                    continue
                # Add all eligible items as fallback
                fallback_candidates.append((item, 0.0))  # Zero similarity indicates fallback
            
            candidates = fallback_candidates
        
        # Create ranked recommendations
        recommendations = []
        for rank, (item, score) in enumerate(candidates[:top_k], start=1):
            recommendations.append(Recommendation(item=item, similarity_score=float(score), rank=rank))
        
        execution_time = time.time() - start_time
        
        return recommendations, execution_time

    def recommend_similar_to_item(
        self,
        reference_item_id: str,
        user_id: Optional[str] = None,
        top_k: int = 10
    ) -> Tuple[List[Recommendation], float]:
        """
        Find items similar to a specific reference item.
        
        Args:
            reference_item_id: ID of the item to find similar items for
            user_id: User's ID to exclude their own items
            top_k: Number of recommendations to return
            
        Returns:
            Tuple of (list of recommendations, execution time in seconds)
        """
        # Find reference item
        reference_item = None
        for item in self._active_items:
            if item.id == reference_item_id:
                reference_item = item
                break
        
        if reference_item is None:
            return [], 0.0

        # Use the item's text as the "user interest"
        # Exclude the reference item itself from recommendations
        return self.recommend(
            user_interest=reference_item.get_combined_text(),
            user_id=user_id,
            top_k=top_k,
            exclude_item_ids=[reference_item_id]
        )

    def get_statistics(self) -> dict:
        """
        Get statistics about the recommender index.
        
        Returns:
            Dictionary with index statistics
        """
        if self.vectorizer is None:
            return {
                'total_items': len(self.items),
                'indexed_items': 0,
                'vocabulary_size': 0,
                'avg_document_length': 0
            }
        
        return {
            'total_items': len(self.items),
            'indexed_items': len(self._active_items),
            'vocabulary_size': len(self.vectorizer.vocabulary_),
            'avg_document_length': np.mean([len(text.split()) for text in [self._preprocess_text(item.get_combined_text()) for item in self._active_items]])
        }
