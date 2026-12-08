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
        search_history: Optional[str] = None,
        viewed_items: Optional[str] = None,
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
        Generate recommendations based on user interest and profile with explicit history weighting.
        
        Args:
            user_interest: Text describing what the user is currently looking for
            search_history: Recent search queries (space-separated)
            viewed_items: Recently viewed item details (title, description, category)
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

        # Weights for different interest components
        CURRENT_SEARCH_WEIGHT = 1.0
        SEARCH_HISTORY_WEIGHT = 0.5
        VIEWED_ITEMS_WEIGHT = 0.3

        # Calculate similarity for current search
        current_search_similarities = None
        current_search_text = ""
        if user_interest and user_interest.strip():
            current_search_text = self._preprocess_text(user_interest)
            current_search_vector = self.vectorizer.transform([current_search_text])
            current_search_similarities = cosine_similarity(current_search_vector, self.item_vectors).flatten()
        else:
            # Empty current search: zero contribution
            current_search_similarities = np.zeros(len(self._active_items))

        # Calculate similarity for search history
        search_history_similarities = None
        if search_history and search_history.strip():
            search_history_text = self._preprocess_text(search_history)
            search_history_vector = self.vectorizer.transform([search_history_text])
            search_history_similarities = cosine_similarity(search_history_vector, self.item_vectors).flatten()
        else:
            search_history_similarities = np.zeros(len(self._active_items))

        # Calculate similarity for viewed items
        viewed_items_similarities = None
        if viewed_items and viewed_items.strip():
            viewed_items_text = self._preprocess_text(viewed_items)
            viewed_items_vector = self.vectorizer.transform([viewed_items_text])
            viewed_items_similarities = cosine_similarity(viewed_items_vector, self.item_vectors).flatten()
        else:
            viewed_items_similarities = np.zeros(len(self._active_items))

        # Create list of (item, combined_score)
        candidates = []
        for idx, current_search_sim in enumerate(current_search_similarities):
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
            
            # Combine similarity scores with explicit weights
            combined_score = current_search_sim * CURRENT_SEARCH_WEIGHT
            combined_score += search_history_similarities[idx] * SEARCH_HISTORY_WEIGHT
            combined_score += viewed_items_similarities[idx] * VIEWED_ITEMS_WEIGHT
            
            # Apply categorical boosts
            # Use small additive boosts to avoid overwhelming textual similarity
            if category_boost:
                # Boost if category matches keywords in any interest component
                all_interest_text = f"{current_search_text} {search_history or ''} {viewed_items or ''}"
                if item.category.lower() in all_interest_text.lower():
                    combined_score += 0.01  # Small boost for category match
            
            if course_boost and user_course:
                # Boost if course matches
                if item.course.lower() == user_course.lower() or item.course == "All courses":
                    combined_score += 0.005  # Small boost for course match
            
            if course_boost and user_year:
                # Boost if year matches
                if item.year == user_year:
                    combined_score += 0.002  # Small boost for year match
            
            candidates.append((item, combined_score))
        
        # Sort by combined similarity score (descending)
        candidates.sort(key=lambda x: x[1], reverse=True)
        
        # Keep all candidates with non-negative similarity
        candidates = [(item, score) for item, score in candidates if score >= 0]
        
        # General recommendation strategy: if no text matches (all scores near zero)
        # Use course/year matching and item condition as ranking signals
        if not candidates or all(score < 0.01 for _, score in candidates):
            # Return items that pass filters with general ranking
            general_candidates = []
            for item in self._active_items:
                # Apply same exclusions
                if user_id and item.owner_id == user_id:
                    continue
                if item.id in exclude_item_ids:
                    continue
                if preferred_type and item.type != preferred_type:
                    continue
                
                # General ranking strategy
                general_score = 0.01  # Base score
                
                # Course/year matching (stronger signal for general recommendations)
                if course_boost and user_course:
                    if item.course.lower() == user_course.lower() or item.course == "All courses":
                        general_score += 0.02
                if course_boost and user_year:
                    if item.year == user_year:
                        general_score += 0.01
                
                # Condition-based ranking (favor newer items)
                if item.condition.lower() == "new":
                    general_score += 0.005
                elif item.condition.lower() == "like new":
                    general_score += 0.003
                
                # Small random factor to add variety when scores are tied
                general_score += np.random.uniform(0, 0.001)
                
                general_candidates.append((item, general_score))
            
            candidates = general_candidates
        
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
        Find items similar to a specific reference item within the same category.
        
        Args:
            reference_item_id: ID of the item to find similar items for
            user_id: User's ID to exclude their own items
            top_k: Number of recommendations to return
            
        Returns:
            Tuple of (list of recommendations, execution time in seconds)
        """
        start_time = time.time()
        
        # Find reference item
        reference_item = None
        for item in self._active_items:
            if item.id == reference_item_id:
                reference_item = item
                break
        
        if reference_item is None:
            return [], 0.0

        # Get reference category (normalized for comparison)
        reference_category = reference_item.category.strip().lower()
        
        # Filter items to only include same-category active items
        # Exclude reference item and user's own items
        same_category_items = []
        for item in self._active_items:
            # Skip reference item
            if item.id == reference_item_id:
                continue
            # Skip user's own items
            if user_id and item.owner_id == user_id:
                continue
            # Only include items from same category (case-insensitive, trimmed)
            if item.category.strip().lower() == reference_category:
                same_category_items.append(item)
        
        # If no same-category items exist, return empty list
        if not same_category_items:
            return [], 0.0
        
        # Create a temporary recommender with only same-category items
        # This ensures we only rank within the category and don't use general fallback
        temp_recommender = ItemRecommender(same_category_items)
        
        # Get recommendations using the reference item's text
        # Since we're using a filtered recommender, no general fallback will apply
        recommendations, _ = temp_recommender.recommend(
            user_interest=reference_item.get_combined_text(),
            user_id=None,  # Already filtered user's items above
            top_k=top_k,
            exclude_item_ids=[],  # Already excluded reference item above
            category_boost=False,  # No category boost needed since all are same category
            course_boost=True
        )
        
        execution_time = time.time() - start_time
        
        return recommendations, execution_time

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
