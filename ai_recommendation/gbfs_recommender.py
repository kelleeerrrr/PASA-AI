"""
Greedy Best-First Search (GBFS) Recommender for PASA.
Classical AI search algorithm for item recommendations.
"""

import time
import re
import heapq
import logging
from typing import List, Optional, Tuple, Dict, Set
from dataclasses import dataclass, field
from collections import deque

# Configure logging
logger = logging.getLogger(__name__)

try:
    from ai_recommendation.data_loader import Item, ListingType, ItemStatus
except ImportError:
    from data_loader import Item, ListingType, ItemStatus


# Category alias mapping for normalization
CATEGORY_ALIASES = {
    "textbook": "textbooks",
    "textbooks": "textbooks",
    "lab gown": "lab gowns",
    "lab gowns": "lab gowns",
    "uniform": "uniforms",
    "uniforms": "uniforms",
    "calculator": "calculators",
    "calculators": "calculators",
    "drafting tool": "drafting tools",
    "drafting tools": "drafting tools",
}


@dataclass
class Recommendation:
    """Represents a recommended item with its heuristic score."""
    item: Item
    similarity_score: float  # Represents heuristic score (kept for API compatibility)
    rank: int


@dataclass
class SearchStats:
    """Statistics for search execution."""
    preprocessing_time: float = 0.0
    search_time: float = 0.0
    total_time: float = 0.0
    nodes_generated: int = 0
    nodes_popped: int = 0
    unique_nodes_visited: int = 0
    component_restart_count: int = 0
    # Graph statistics
    graph_node_count: int = 0
    graph_edge_count: int = 0
    graph_average_degree: float = 0.0
    graph_max_degree: int = 0
    graph_density: float = 0.0
    graph_connected_component_count: int = 0


@dataclass
class GraphStats:
    """Statistics for the constructed graph."""
    node_count: int = 0
    edge_count: int = 0
    average_degree: float = 0.0
    max_degree: int = 0
    graph_density: float = 0.0
    connected_component_count: int = 0


class TextNormalizer:
    """Text normalization and tokenization utilities."""
    
    @staticmethod
    def normalize_and_tokenize(text: str) -> Set[str]:
        """
        Normalize text and extract tokens.
        
        Procedure:
        1. Convert to lowercase
        2. Replace non-alphanumeric characters (except spaces) with spaces
        3. Split on whitespace
        4. Filter to tokens with length >= 3
        5. Keep all tokens (no stop word removal)
        6. Convert to set to remove duplicates
        
        Args:
            text: Input text string
            
        Returns:
            Set of normalized tokens
        """
        if not text:
            return set()
        
        # Convert to lowercase
        text = text.lower()
        
        # Replace non-alphanumeric characters (except spaces) with spaces
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        
        # Split on whitespace
        tokens = text.split()
        
        # Filter to tokens with length >= 3
        tokens = [t for t in tokens if len(t) >= 3]
        
        # Convert to set to remove duplicates
        return set(tokens)


class AttributeNormalizer:
    """Attribute normalization utilities."""
    
    @staticmethod
    def normalize_category(category: Optional[str]) -> Optional[str]:
        """
        Normalize category string.
        
        Procedure:
        1. Strip leading/trailing whitespace
        2. Convert to lowercase
        3. Apply category alias mapping
        
        Args:
            category: Category string
            
        Returns:
            Normalized category string or None
        """
        if not category:
            return None
        
        # Strip and lowercase
        normalized = category.strip().lower()
        
        # Apply alias mapping
        if normalized in CATEGORY_ALIASES:
            normalized = CATEGORY_ALIASES[normalized]
        
        return normalized
    
    @staticmethod
    def normalize_course(course: Optional[str]) -> Optional[str]:
        """
        Normalize course string.
        
        Procedure:
        1. Strip leading/trailing whitespace
        2. Convert to lowercase
        3. Handle missing values
        
        Args:
            course: Course string
            
        Returns:
            Normalized course string or None
        """
        if not course:
            return None
        
        normalized = course.strip().lower()
        
        # Handle empty string after strip
        if not normalized:
            return None
        
        # Handle "all courses" as a special case
        if normalized == "all courses":
            return None  # Treat as no course restriction
        
        return normalized
    
    @staticmethod
    def normalize_year(year: Optional[str]) -> Optional[str]:
        """
        Normalize year string.
        
        Procedure:
        1. Strip leading/trailing whitespace
        2. Keep original case (year strings like "1st year" are case-sensitive)
        3. Handle missing values
        
        Args:
            year: Year string
            
        Returns:
            Normalized year string or None
        """
        if not year:
            return None
        
        normalized = year.strip()
        
        # Handle empty string after strip
        if not normalized:
            return None
        
        return normalized


class HeuristicCalculator:
    """Heuristic calculation for GBFS."""
    
    @staticmethod
    def calculate_keyword_score(
        target_keywords: Set[str],
        item_keywords: Set[str]
    ) -> float:
        """
        Calculate keyword score.

        keyword_score = |target_keywords ∩ item_keywords| / |target_keywords|

        Args:
            target_keywords: Set of target keywords
            item_keywords: Set of item keywords

        Returns:
            Keyword score in range [0, 1]
        """
        if not target_keywords:
            return 0.0

        intersection = target_keywords & item_keywords
        return len(intersection) / len(target_keywords)

    @staticmethod
    def calculate_weighted_keyword_score(
        item_keywords: Set[str],
        saved_keywords: Set[str],
        viewed_keywords: Set[str],
        search_keywords: Set[str],
        viewed_keyword_sets: Optional[List[Set[str]]] = None
    ) -> float:
        """
        Calculate weighted keyword score with recency-weighted viewed item aggregation.

        When viewed_keyword_sets is provided (structured records), calculates score per viewed item
        and uses recency-weighted sum to allow new views to influence recommendations.

        When viewed_keyword_sets is None (legacy), uses union-based normalization.

        Weights: saved=2.0, viewed=1.0, search=1.0

        Args:
            item_keywords: Item's keyword set
            saved_keywords: Saved item keywords
            viewed_keywords: Viewed item keywords (legacy combined set)
            search_keywords: Search history keywords
            viewed_keyword_sets: List of individual viewed item keyword sets (optional)

        Returns:
            Weighted keyword score in range [0, 1]
        """
        saved_overlap = len(saved_keywords & item_keywords)
        search_overlap = len(search_keywords & item_keywords)
        
        # If structured viewed keyword sets are provided, use recency-weighted scoring
        if viewed_keyword_sets:
            # Calculate overlap with each viewed item separately
            viewed_overlaps = [len(viewed_set & item_keywords) for viewed_set in viewed_keyword_sets]
            
            # Recency-weighted sum: newer items (lower index) get higher weight
            # Weight formula: 1.0 / (index + 1) -> first item=1.0, second=0.5, third=0.33...
            weighted_viewed_overlap = sum(
                overlap * (1.0 / (i + 1))
                for i, overlap in enumerate(viewed_overlaps)
            )
            
            # Normalize by sum of weights to avoid unbounded inflation
            # Sum of weights for n items: 1 + 1/2 + 1/3 + ... + 1/n ≈ ln(n) + 1
            num_viewed = len(viewed_keyword_sets)
            weight_sum = sum(1.0 / (i + 1) for i in range(num_viewed))
            
            # Normalize weighted overlap by weight sum and max individual set size
            max_viewed_size = max(len(s) for s in viewed_keyword_sets) if viewed_keyword_sets else 1
            saved_size = len(saved_keywords)
            search_size = len(search_keywords)
            
            # Use max individual set size as normalization factor
            total_unique = max(saved_size, max_viewed_size, search_size, 1)
            
            # Normalize weighted viewed overlap by weight sum to keep it in [0, max_viewed_size]
            normalized_viewed_overlap = weighted_viewed_overlap / weight_sum if weight_sum > 0 else 0
            
            weighted_overlap = (2.0 * saved_overlap + 1.0 * normalized_viewed_overlap + 1.0 * search_overlap)
            score = min(weighted_overlap / total_unique, 1.0)
            
            logger.info(f"  weighted_score (structured): saved_overlap={saved_overlap}, weighted_viewed_overlap={weighted_viewed_overlap:.4f}, normalized_viewed_overlap={normalized_viewed_overlap:.4f}, search_overlap={search_overlap}, total_unique={total_unique}, score={score:.4f}")
            return score
        else:
            # Legacy union-based normalization
            viewed_overlap = len(viewed_keywords & item_keywords)
            total_unique = len(saved_keywords | viewed_keywords | search_keywords)
            
            if total_unique > 0:
                weighted_overlap = (2.0 * saved_overlap + 1.0 * viewed_overlap + 1.0 * search_overlap)
                score = weighted_overlap / total_unique
                logger.info(f"  weighted_score (legacy): saved_overlap={saved_overlap}, viewed_overlap={viewed_overlap}, search_overlap={search_overlap}, total_unique={total_unique}, score={score:.4f}")
                return score
            return 0.0

    @staticmethod
    def calculate_personalized_heuristic(
        item_keywords: Set[str],
        saved_keywords: Set[str],
        viewed_keywords: Set[str],
        search_keywords: Set[str],
        target_category: Optional[str],
        item_category: str,
        target_course: Optional[str],
        item_course: str,
        target_year: Optional[str],
        item_year: str,
        viewed_keyword_sets: Optional[List[Set[str]]] = None
    ) -> float:
        """
        Calculate heuristic for Personalized Recommendations.

        h = (0.6 × keyword_score) + (0.2 × category_score) + (0.1 × course_score) + (0.1 × year_score)

        Args:
            item_keywords: Item's keyword set
            saved_keywords: Saved item keywords
            viewed_keywords: Viewed item keywords
            search_keywords: Search history keywords
            target_category: Normalized target category
            item_category: Item's category (will be normalized)
            target_course: Normalized target course
            item_course: Item's course (will be normalized)
            target_year: Target year
            item_year: Item's year
            viewed_keyword_sets: List of individual viewed item keyword sets (optional)

        Returns:
            Heuristic score in range [0, 1]
        """
        # Normalize attributes
        norm_item_category = AttributeNormalizer.normalize_category(item_category)
        norm_item_course = AttributeNormalizer.normalize_course(item_course)

        # Keyword score (weighted)
        keyword_score = HeuristicCalculator.calculate_weighted_keyword_score(
            item_keywords, saved_keywords, viewed_keywords, search_keywords, viewed_keyword_sets
        )
        
        # Category score
        if target_category and norm_item_category:
            category_score = 1.0 if norm_item_category == target_category else 0.0
        else:
            category_score = 0.0
        
        # Course score
        if target_course and norm_item_course:
            course_score = 1.0 if norm_item_course == target_course else 0.0
        elif norm_item_course == "all courses":
            course_score = 0.0
        else:
            course_score = 0.0
        
        # Year score
        if target_year and item_year:
            year_score = 1.0 if item_year == target_year else 0.0
        else:
            year_score = 0.0
        
        # Combine with weights
        h = (0.6 * keyword_score) + (0.2 * category_score) + (0.1 * course_score) + (0.1 * year_score)
        
        logger.debug(f"    calculate_personalized_heuristic: keyword={keyword_score:.4f}, category={category_score:.4f}, course={course_score:.4f}, year={year_score:.4f}, h={h:.4f}")
        
        return h
    
    @staticmethod
    def calculate_similar_heuristic(
        item_keywords: Set[str],
        reference_keywords: Set[str],
        reference_course: Optional[str],
        item_course: str,
        reference_year: Optional[str],
        item_year: str
    ) -> float:
        """
        Calculate heuristic for Similar Item Finder.
        
        h = (0.6 × keyword_score) + (0.2 × course_score) + (0.2 × year_score)
        
        Args:
            item_keywords: Item's keyword set
            reference_keywords: Reference item's keyword set
            reference_course: Normalized reference course
            item_course: Item's course (will be normalized)
            reference_year: Reference year
            item_year: Item's year
            
        Returns:
            Heuristic score in range [0, 1]
        """
        # Normalize course
        norm_item_course = AttributeNormalizer.normalize_course(item_course)
        
        # Keyword score
        keyword_score = HeuristicCalculator.calculate_keyword_score(
            reference_keywords, item_keywords
        )
        
        # Course score
        if reference_course and norm_item_course:
            course_score = 1.0 if norm_item_course == reference_course else 0.0
        elif norm_item_course == "all courses":
            course_score = 0.0
        else:
            course_score = 0.0
        
        # Year score
        if reference_year and item_year:
            year_score = 1.0 if item_year == reference_year else 0.0
        else:
            year_score = 0.0
        
        # Combine with weights
        h = (0.6 * keyword_score) + (0.2 * course_score) + (0.2 * year_score)
        
        return h


class RelevanceChecker:
    """Relevance condition checker."""
    
    @staticmethod
    def is_personalized_relevant(
        keyword_score: float,
        category_score: float,
        course_score: float,
        year_score: float
    ) -> bool:
        """
        Check if a listing is relevant for Personalized Recommendations.
        
        A listing is relevant if ANY of the following is true:
        1. keyword_score > 0
        2. category_score = 1
        3. course_score = 1
        4. year_score = 1
        
        Args:
            keyword_score: Keyword overlap score
            category_score: Category match score
            course_score: Course match score
            year_score: Year match score
            
        Returns:
            True if relevant, False otherwise
        """
        return (keyword_score > 0 or 
                category_score == 1.0 or 
                course_score == 1.0 or 
                year_score == 1.0)
    
    @staticmethod
    def is_similar_relevant(
        keyword_score: float,
        course_score: float,
        year_score: float
    ) -> bool:
        """
        Check if a listing is relevant for Similar Item Finder.
        
        A listing is relevant if ANY of the following is true:
        1. keyword_score > 0
        2. course_score = 1
        3. year_score = 1
        
        Args:
            keyword_score: Keyword overlap score
            course_score: Course match score
            year_score: Year match score
            
        Returns:
            True if relevant, False otherwise
        """
        return (keyword_score > 0 or 
                course_score == 1.0 or 
                year_score == 1.0)


class SeedSelector:
    """Seed selection for GBFS initialization."""
    
    @staticmethod
    def select_personalized_seeds(
        eligible_items: List[Item],
        target_keywords: Set[str],
        target_category: Optional[str],
        target_course: Optional[str],
        target_year: Optional[str],
        threshold: float = 0.75,
        max_seeds: int = 3
    ) -> List[Item]:
        """
        Select seeds for Personalized Recommendations with multi-interest support.
        
        Groups items by category and selects seeds from multiple relevant categories
        to enable multi-interest personalization.
        
        Args:
            eligible_items: List of eligible items
            target_keywords: Target keyword set
            target_category: Normalized target category
            target_course: Normalized target course
            target_year: Target year
            threshold: Keyword score threshold for primary seeds
            max_seeds: Maximum number of seeds to select
            
        Returns:
            List of selected seeds (max max_seeds items)
        """
        if not eligible_items:
            return []
        
        # Calculate keyword scores for all items
        item_scores = []
        for item in eligible_items:
            item_keywords = TextNormalizer.normalize_and_tokenize(
                item.get_combined_text()
            )
            keyword_score = HeuristicCalculator.calculate_keyword_score(
                target_keywords, item_keywords
            )
            item_scores.append((item, keyword_score))
        
        # Group items by category with their scores for multi-interest selection
        category_items = {}
        for item, score in item_scores:
            norm_cat = AttributeNormalizer.normalize_category(item.category)
            if norm_cat not in category_items:
                category_items[norm_cat] = []
            category_items[norm_cat].append((item, score))
        
        # Sort items within each category by score (descending)
        for cat in category_items:
            category_items[cat].sort(key=lambda x: (-x[1], x[0].id))
        
        # Calculate category relevance based on target_category
        # Categories matching target_category get highest priority
        category_priority = {}
        for cat in category_items:
            if target_category and cat == target_category:
                category_priority[cat] = 3  # Highest priority
            elif target_category and cat in CATEGORY_ALIASES.get(target_category, set()):
                category_priority[cat] = 3  # Alias match
            else:
                category_priority[cat] = 1  # Standard priority
        
        # Sort categories by priority and then by best item score
        sorted_categories = sorted(
            category_items.keys(),
            key=lambda c: (-category_priority[c], -category_items[c][0][1] if category_items[c] else 0)
        )
        
        # Select seeds from multiple categories
        # Limit seeds per category to ensure diversity
        seeds = []
        seeds_per_category = max(1, max_seeds // 3)  # At least 1, up to max_seeds/3 per category
        categories_used = 0
        
        for cat in sorted_categories:
            if len(seeds) >= max_seeds:
                break
            
            # Take top items from this category
            cat_items = category_items[cat]
            cat_seeds_to_take = min(seeds_per_category, max_seeds - len(seeds))
            
            for i in range(min(cat_seeds_to_take, len(cat_items))):
                seeds.append(cat_items[i])
            
            categories_used += 1
        
        # If still need more seeds, use attribute matches
        if len(seeds) < max_seeds:
            remaining_items = [
                item for item in eligible_items 
                if item not in [s[0] for s in seeds]
            ]
            
            # Category match
            if target_category and len(seeds) < max_seeds:
                category_matches = [
                    (item, 0.0) for item in remaining_items
                    if AttributeNormalizer.normalize_category(item.category) == target_category
                ]
                category_matches.sort(key=lambda x: x[0].id)
                seeds.extend(category_matches)
                remaining_items = [
                    item for item in remaining_items 
                    if item not in [s[0] for s in category_matches]
                ]
            
            # Course match
            if target_course and len(seeds) < max_seeds:
                course_matches = [
                    (item, 0.0) for item in remaining_items
                    if AttributeNormalizer.normalize_course(item.course) == target_course
                ]
                course_matches.sort(key=lambda x: x[0].id)
                seeds.extend(course_matches)
                remaining_items = [
                    item for item in remaining_items 
                    if item not in [s[0] for s in course_matches]
                ]
            
            # Year match
            if target_year and len(seeds) < max_seeds:
                year_matches = [
                    (item, 0.0) for item in remaining_items
                    if item.year == target_year
                ]
                year_matches.sort(key=lambda x: x[0].id)
                seeds.extend(year_matches)
        
        # Extract items and limit to max_seeds
        selected_items = [s[0] for s in seeds[:max_seeds]]
        
        logger.info(f"select_personalized_seeds: target_category={target_category}, target_course={target_course}, target_year={target_year}")
        logger.info(f"  categories_considered: {len(sorted_categories)}, categories_used: {categories_used}")
        logger.info(f"  seeds_per_category: {seeds_per_category}, total_seeds: {len(selected_items)}")
        for i, item in enumerate(selected_items):
            logger.info(f"  seed[{i}]: id='{item.id}', title='{item.title}', category='{item.category}', course='{item.course}', year='{item.year}'")
        
        return selected_items
    
    @staticmethod
    def select_similar_seeds(
        eligible_items: List[Item],
        reference_keywords: Set[str],
        reference_category: str,
        reference_course: Optional[str],
        reference_year: Optional[str],
        threshold: float = 0.75,
        max_seeds: int = 3
    ) -> List[Item]:
        """
        Select seeds for Similar Item Finder.
        
        Args:
            eligible_items: List of eligible items (already filtered by same category)
            reference_keywords: Reference item's keyword set
            reference_category: Normalized reference category
            reference_course: Normalized reference course
            reference_year: Reference year
            threshold: Keyword score threshold for primary seeds
            max_seeds: Maximum number of seeds to select
            
        Returns:
            List of selected seeds (max max_seeds items)
        """
        if not eligible_items:
            return []
        
        # Calculate keyword scores for all items
        item_scores = []
        for item in eligible_items:
            item_keywords = TextNormalizer.normalize_and_tokenize(
                item.get_combined_text()
            )
            keyword_score = HeuristicCalculator.calculate_keyword_score(
                reference_keywords, item_keywords
            )
            item_scores.append((item, keyword_score))
        
        # Primary seeds: keyword_score >= threshold
        primary_seeds = [
            (item, score) for item, score in item_scores 
            if score >= threshold
        ]
        primary_seeds.sort(key=lambda x: (-x[1], x[0].id))
        
        # Fill remaining slots with positive scores below threshold
        fill_seeds = [
            (item, score) for item, score in item_scores 
            if 0 < score < threshold and item not in [s[0] for s in primary_seeds]
        ]
        fill_seeds.sort(key=lambda x: (-x[1], x[0].id))
        
        # Combine
        seeds = primary_seeds + fill_seeds
        
        # If still need more seeds, use attribute matches
        if len(seeds) < max_seeds:
            remaining_items = [
                item for item in eligible_items 
                if item not in [s[0] for s in seeds]
            ]
            
            # Course match
            if reference_course and len(seeds) < max_seeds:
                course_matches = [
                    (item, 0.0) for item in remaining_items
                    if AttributeNormalizer.normalize_course(item.course) == reference_course
                ]
                course_matches.sort(key=lambda x: x[0].id)
                seeds.extend(course_matches)
                remaining_items = [
                    item for item in remaining_items 
                    if item not in [s[0] for s in course_matches]
                ]
            
            # Year match
            if reference_year and len(seeds) < max_seeds:
                year_matches = [
                    (item, 0.0) for item in remaining_items
                    if item.year == reference_year
                ]
                year_matches.sort(key=lambda x: x[0].id)
                seeds.extend(year_matches)
        
        # Extract items and limit to max_seeds
        selected_items = [s[0] for s in seeds[:max_seeds]]
        
        return selected_items

    @staticmethod
    def select_personalized_seeds_with_cold_start(
        eligible_items: List[Item],
        target_keywords: Set[str],
        target_category: Optional[str],
        target_course: Optional[str],
        target_year: Optional[str]
    ) -> List[Item]:
        """
        Select seeds for cold-start users with deterministic sorting.

        Priority: attribute match > keyword score > item_id

        Args:
            eligible_items: List of eligible items
            target_keywords: Target keyword set
            target_category: Target category
            target_course: Target course
            target_year: Target year

        Returns:
            List of selected seeds (max 3 items)
        """
        def sort_key(item):
            course_match = 1 if target_course and AttributeNormalizer.normalize_course(item.course) == target_course else 0
            year_match = 1 if target_year and item.year == target_year else 0
            category_match = 1 if target_category and AttributeNormalizer.normalize_category(item.category) == target_category else 0
            item_keywords = TextNormalizer.normalize_and_tokenize(item.get_combined_text())
            keyword_score = len(target_keywords & item_keywords) / len(target_keywords) if target_keywords else 0
            return (-course_match, -year_match, -category_match, -keyword_score, item.id)

        sorted_items = sorted(eligible_items, key=sort_key)
        return sorted_items[:3]


class GraphBuilder:
    """Graph construction for GBFS."""
    
    @staticmethod
    def calculate_jaccard_similarity(
        keywords1: Set[str],
        keywords2: Set[str]
    ) -> float:
        """
        Calculate Jaccard similarity between two keyword sets.
        
        Jaccard = |A ∩ B| / |A ∪ B|
        
        Args:
            keywords1: First keyword set
            keywords2: Second keyword set
            
        Returns:
            Jaccard similarity in range [0, 1]
        """
        if not keywords1 or not keywords2:
            return 0.0
        
        intersection = keywords1 & keywords2
        union = keywords1 | keywords2
        
        return len(intersection) / len(union) if union else 0.0
    
    @staticmethod
    def build_graph(
        eligible_items: List[Item]
    ) -> Tuple[Dict[str, List[Item]], GraphStats]:
        """
        Build undirected graph from eligible items.
        
        Edge rule: Same normalized category AND 
                   (Jaccard >= 0.3 OR same normalized course OR same normalized year)
        
        Args:
            eligible_items: List of eligible items
            
        Returns:
            Tuple of (adjacency list keyed by item_id, graph statistics)
        """
        # Precompute keywords and normalized attributes for all items
        item_data = {}
        for item in eligible_items:
            keywords = TextNormalizer.normalize_and_tokenize(
                item.get_combined_text()
            )
            norm_category = AttributeNormalizer.normalize_category(item.category)
            norm_course = AttributeNormalizer.normalize_course(item.course)
            norm_year = AttributeNormalizer.normalize_year(item.year)
            item_data[item.id] = {
                'item': item,
                'keywords': keywords,
                'norm_category': norm_category,
                'norm_course': norm_course,
                'norm_year': norm_year
            }
        
        # Build adjacency list keyed by item_id
        adjacency: Dict[str, List[Item]] = {item.id: [] for item in eligible_items}
        
        # Check all pairs for edges
        for i, item_a in enumerate(eligible_items):
            for item_b in eligible_items[i+1:]:
                data_a = item_data[item_a.id]
                data_b = item_data[item_b.id]
                
                # Same category check - skip for cross-category edges
                # For personalized recommendations, we want cross-category edges
                # For similar item finder, same-category filtering is applied separately
                # So we build a connected graph with cross-category edges based on similarity
                
                # Jaccard similarity check
                jaccard = GraphBuilder.calculate_jaccard_similarity(
                    data_a['keywords'], data_b['keywords']
                )
                
                # Same course or same year check
                same_course = (data_a['norm_course'] == data_b['norm_course'] and 
                              data_a['norm_course'] is not None)
                same_year = (data_a['norm_year'] == data_b['norm_year'] and 
                            data_a['norm_year'] is not None)
                
                # Edge rule: include cross-category edges for high similarity
                # Same category: lower threshold (0.3) or attribute match
                # Different category: higher threshold (0.5) for strong similarity
                same_category = (data_a['norm_category'] == data_b['norm_category'])
                
                if same_category:
                    # Same category: use original rule
                    if jaccard >= 0.3 or same_course or same_year:
                        adjacency[item_a.id].append(item_b)
                        adjacency[item_b.id].append(item_a)
                else:
                    # Cross-category: only for strong keyword similarity
                    if jaccard >= 0.5:
                        adjacency[item_a.id].append(item_b)
                        adjacency[item_b.id].append(item_a)
        
        # Sort adjacency lists by ID for determinism
        for item_id in adjacency:
            adjacency[item_id].sort(key=lambda x: x.id)
        
        # Calculate graph statistics
        stats = GraphBuilder.calculate_graph_stats(adjacency, eligible_items)
        
        return adjacency, stats
    
    @staticmethod
    def calculate_graph_stats(
        adjacency: Dict[str, List[Item]],
        eligible_items: List[Item]
    ) -> GraphStats:
        """
        Calculate graph statistics.
        
        Args:
            adjacency: Adjacency list keyed by item_id
            eligible_items: List of eligible items
            
        Returns:
            GraphStats object
        """
        node_count = len(eligible_items)
        edge_count = sum(len(neighbors) for neighbors in adjacency.values()) // 2
        
        if node_count > 0:
            max_degree = max(len(neighbors) for neighbors in adjacency.values())
            average_degree = (2 * edge_count) / node_count if node_count > 1 else 0
            graph_density = (2 * edge_count) / (node_count * (node_count - 1)) if node_count > 1 else 0
        else:
            max_degree = 0
            average_degree = 0
            graph_density = 0
        
        # Count connected components using BFS
        visited = set()
        component_count = 0
        for item in eligible_items:
            if item.id not in visited:
                component_count += 1
                # BFS to mark all nodes in this component
                queue = deque([item.id])
                visited.add(item.id)
                while queue:
                    current_id = queue.popleft()
                    for neighbor in adjacency[current_id]:
                        if neighbor.id not in visited:
                            visited.add(neighbor.id)
                            queue.append(neighbor.id)
        
        return GraphStats(
            node_count=node_count,
            edge_count=edge_count,
            average_degree=average_degree,
            max_degree=max_degree,
            graph_density=graph_density,
            connected_component_count=component_count
        )


class DiversitySelector:
    """Diversity-aware recommendation selection (experimental)."""

    @staticmethod
    def select_diverse_recommendations(
        candidates: List[Tuple[Item, float]],
        top_k: int,
        relevance_threshold: float = 0.2
    ) -> List[Tuple[Item, float, float]]:
        """
        Iterative greedy selection with diversity penalties.
        Returns (item, adjusted_score, original_heuristic_score).

        Args:
            candidates: List of (item, heuristic_score)
            top_k: Number of final recommendations
            relevance_threshold: Minimum score to apply diversity penalties (experimental)

        Returns:
            List of (item, adjusted_score, original_heuristic_score) for top_k diverse recommendations
        """
        if not candidates:
            return []

        # Sort by original heuristic score
        sorted_candidates = sorted(candidates, key=lambda x: -x[1])

        # Take top 2× top_k for diversity selection pool
        pool_size = min(len(sorted_candidates), top_k * 2)
        pool = sorted_candidates[:pool_size]

        if len(pool) <= top_k:
            # No diversity selection needed, return original scores as adjusted
            return [(item, score, score) for item, score in pool[:top_k]]

        selected = []
        selected_ids = set()
        remaining = pool.copy()

        while len(selected) < top_k and remaining:
            best_candidate = None
            best_adjusted_score = -float('inf')

            # Calculate adjusted scores for remaining candidates
            for item, original_score in remaining:
                if item.id in selected_ids:
                    continue

                # Calculate diversity penalties based on already-selected items
                category_count = sum(1 for s_item, _, _ in selected if s_item.category == item.category)
                type_count = sum(1 for s_item, _, _ in selected if s_item.type == item.type)

                category_penalty = 0.05 * category_count
                type_penalty = 0.03 * type_count

                # Similarity penalty with already-selected items
                similarity_penalty = 0.0
                item_keywords = TextNormalizer.normalize_and_tokenize(item.get_combined_text())
                for s_item, _, _ in selected:
                    s_keywords = TextNormalizer.normalize_and_tokenize(s_item.get_combined_text())
                    jaccard = GraphBuilder.calculate_jaccard_similarity(item_keywords, s_keywords)
                    similarity_penalty = max(similarity_penalty, 0.1 * jaccard)

                # Only apply penalties if score is above relevance threshold
                if original_score >= relevance_threshold:
                    adjusted_score = original_score - category_penalty - type_penalty - similarity_penalty
                else:
                    adjusted_score = original_score

                # Track best candidate
                if adjusted_score > best_adjusted_score:
                    best_adjusted_score = adjusted_score
                    best_candidate = (item, adjusted_score, original_score)

            if best_candidate:
                selected.append(best_candidate)
                selected_ids.add(best_candidate[0].id)
                # Remove from remaining using item ID
                remaining = [(item, score) for item, score in remaining if item.id != best_candidate[0].id]
            else:
                break

        return selected


class GBFSRecommender:
    """
    Greedy Best-First Search Recommender.
    
    Uses classical AI search algorithm with heuristic guidance for item recommendations.
    """
    
    def __init__(self, items: List[Item]):
        """
        Initialize the GBFS recommender with marketplace items.
        
        Args:
            items: List of available marketplace items
        """
        self.items = items
    
    def recommend(
        self,
        user_interest: str,
        search_history: Optional[str] = None,
        viewed_items: Optional[str] = None,
        saved_items: Optional[List[dict]] = None,
        search_history_structured: Optional[List[dict]] = None,
        viewed_items_structured: Optional[List[dict]] = None,
        user_course: Optional[str] = None,
        user_year: Optional[str] = None,
        user_id: Optional[str] = None,
        preferred_type: Optional[ListingType] = None,
        top_k: int = 10,
        exclude_item_ids: Optional[List[str]] = None
    ) -> Tuple[List[Recommendation], SearchStats]:
        """
        Generate recommendations using GBFS.

        Args:
            user_interest: Text describing what the user is currently looking for
            search_history: Recent search queries (legacy string format)
            viewed_items: Recently viewed item details (legacy string format)
            saved_items: List of saved item records with id, title, description, category, course, year, type
            search_history_structured: Structured search history records (preferred over legacy string)
            viewed_items_structured: Structured viewed item records (preferred over legacy string)
            user_course: User's course
            user_year: User's year level
            user_id: User's ID to exclude their own items
            preferred_type: Preferred listing type
            top_k: Number of recommendations to return
            exclude_item_ids: List of item IDs to exclude

        Returns:
            Tuple of (list of recommendations, search statistics)
        """
        start_time = time.perf_counter()
        stats = SearchStats()

        logger.info("=== DEBUG: GBFS recommend() processing ===")
        logger.info(f"user_interest: '{user_interest}'")
        logger.info(f"search_history: '{search_history}'")
        logger.info(f"viewed_items: '{viewed_items}'")
        logger.info(f"saved_items count: {len(saved_items) if saved_items else 0}")
        logger.info(f"search_history_structured count: {len(search_history_structured) if search_history_structured else 0}")
        logger.info(f"viewed_items_structured count: {len(viewed_items_structured) if viewed_items_structured else 0}")

        # Build separate keyword sets for weighted scoring
        # Prefer structured records if available, otherwise use legacy strings
        saved_keywords = set()
        if saved_items:
            for saved_item in saved_items:
                text = f"{saved_item.get('title', '')} {saved_item.get('description', '')} {saved_item.get('category', '')}"
                saved_keywords.update(TextNormalizer.normalize_and_tokenize(text))
        
        logger.info(f"saved_keywords: {saved_keywords}")

        # Process structured search history if available
        if search_history_structured:
            search_keywords = set()
            for record in search_history_structured:
                # For search records, use the query field
                query = record.get('query', '')
                if query:
                    search_keywords.update(TextNormalizer.normalize_and_tokenize(query))
        else:
            # Fall back to legacy string format
            search_keywords = TextNormalizer.normalize_and_tokenize(search_history or '')
        
        logger.info(f"search_keywords: {search_keywords}")

        # Process structured viewed items if available
        if viewed_items_structured:
            # Build keyword sets per viewed item to avoid dilution
            viewed_keyword_sets = []
            for i, record in enumerate(viewed_items_structured):
                text = f"{record.get('title', '')} {record.get('description', '')} {record.get('category', '')}"
                keywords = TextNormalizer.normalize_and_tokenize(text)
                logger.info(f"viewed_structured[{i}]: category='{record.get('category')}', keywords={keywords}")
                if keywords:
                    viewed_keyword_sets.append(keywords)
            # Combine all viewed keywords for legacy compatibility
            viewed_keywords = set().union(*viewed_keyword_sets) if viewed_keyword_sets else set()
        else:
            # Fall back to legacy string format
            viewed_keywords = TextNormalizer.normalize_and_tokenize(viewed_items or '')
            viewed_keyword_sets = [viewed_keywords] if viewed_keywords else []
        
        logger.info(f"viewed_keywords (union): {viewed_keywords}")
        logger.info(f"viewed_keyword_sets count: {len(viewed_keyword_sets)}")

        # Combined for target text (category extraction and seed selection)
        # Include saved keywords in target_keywords for better seed selection
        saved_text = ' '.join([f"{s.get('title', '')} {s.get('description', '')} {s.get('category', '')}" for s in (saved_items or [])])
        target_text = f"{saved_text} {user_interest} {search_history or ''} {viewed_items or ''}"
        target_keywords = TextNormalizer.normalize_and_tokenize(target_text)
        
        logger.info(f"target_keywords: {target_keywords}")

        # Extract target category from structured records if available
        target_category = None
        category_counts = {}
        
        # Count categories from structured viewed items
        if viewed_items_structured:
            for record in viewed_items_structured:
                category = record.get('category')
                if category:
                    norm_category = AttributeNormalizer.normalize_category(category)
                    if norm_category:
                        category_counts[norm_category] = category_counts.get(norm_category, 0) + 1
        
        # Count categories from saved items
        if saved_items:
            for saved_item in saved_items:
                category = saved_item.get('category')
                if category:
                    norm_category = AttributeNormalizer.normalize_category(category)
                    if norm_category:
                        category_counts[norm_category] = category_counts.get(norm_category, 0) + 1
        
        # If structured records provided category counts, use the most frequent
        if category_counts:
            target_category = max(category_counts, key=category_counts.get)
        else:
            # Fall back to keyword extraction from legacy strings
            for keyword in target_keywords:
                norm_keyword = AttributeNormalizer.normalize_category(keyword)
                if norm_keyword in CATEGORY_ALIASES.values():
                    target_category = norm_keyword
                    break
        
        logger.info(f"category_counts: {category_counts}")
        logger.info(f"target_category: {target_category}")

        target_course = AttributeNormalizer.normalize_course(user_course)
        target_year = AttributeNormalizer.normalize_year(user_year)

        # Detect cold-start: no interaction history
        is_cold_start = (not target_keywords and not saved_keywords and
                         not viewed_keywords and not search_keywords)

        # Preprocessing: Apply hard constraints
        preprocessing_start = time.perf_counter()
        eligible_items = self._apply_hard_constraints(
            self.items, user_id, preferred_type, exclude_item_ids, None, None
        )

        if not eligible_items:
            stats.preprocessing_time = time.perf_counter() - preprocessing_start
            stats.total_time = time.perf_counter() - start_time
            return [], stats

        # Preprocessing: Select seeds
        if is_cold_start:
            if not target_course and not target_year:
                # No profile, no history: return empty
                stats.preprocessing_time = time.perf_counter() - preprocessing_start
                stats.total_time = time.perf_counter() - start_time
                return [], stats

            seeds = SeedSelector.select_personalized_seeds_with_cold_start(
                eligible_items, target_keywords, target_category,
                target_course, target_year
            )
        else:
            seeds = SeedSelector.select_personalized_seeds(
                eligible_items, target_keywords, target_category,
                target_course, target_year
            )
        
        logger.info(f"seeds selected: {len(seeds)}")
        for i, seed in enumerate(seeds[:5]):
            logger.info(f"  seed[{i}]: id='{seed.id}', title='{seed.title}', category='{seed.category}'")
        
        if not seeds:
            stats.preprocessing_time = time.perf_counter() - preprocessing_start
            stats.total_time = time.perf_counter() - start_time
            return [], stats
        
        # Preprocessing: Build graph
        adjacency, graph_stats = GraphBuilder.build_graph(eligible_items)
        stats.preprocessing_time = time.perf_counter() - preprocessing_start
        
        # Copy graph stats to search stats
        stats.graph_node_count = graph_stats.node_count
        stats.graph_edge_count = graph_stats.edge_count
        stats.graph_average_degree = graph_stats.average_degree
        stats.graph_max_degree = graph_stats.max_degree
        stats.graph_density = graph_stats.graph_density
        stats.graph_connected_component_count = graph_stats.connected_component_count
        
        # Search execution - multi-start GBFS for multi-interest exploration
        search_start = time.perf_counter()
        
        # Group seeds by category for multi-start GBFS
        seeds_by_category = {}
        for seed in seeds:
            norm_cat = AttributeNormalizer.normalize_category(seed.category)
            if norm_cat not in seeds_by_category:
                seeds_by_category[norm_cat] = []
            seeds_by_category[norm_cat].append(seed)
        
        logger.info(f"seeds_by_category: {[(cat, len(s)) for cat, s in seeds_by_category.items()]}")
        
        # Run GBFS for each category group
        all_candidates = {}  # Use dict to deduplicate by item ID
        total_component_restarts = 0
        total_nodes_generated = 0
        total_nodes_popped = 0
        total_unique_visited = 0
        
        for category, category_seeds in seeds_by_category.items():
            logger.info(f"Running GBFS for category: {category} with {len(category_seeds)} seeds")
            
            # Collect candidates per category (ensure enough candidates for diversity)
            # Collect top_k * 3 per category to ensure diverse candidates from each interest
            category_top_k = max(top_k * 3, len(category_seeds) * 3)
            
            category_recommendations, component_restart_count, search_stats = self._gbfs_search(
                adjacency, category_seeds, eligible_items, target_keywords, saved_keywords,
                viewed_keywords, search_keywords, target_category, target_course,
                target_year, category_top_k, "personalized", viewed_keyword_sets
            )
            
            # Merge candidates, keeping highest score
            for rec in category_recommendations:
                if rec.item.id not in all_candidates or rec.similarity_score > all_candidates[rec.item.id].similarity_score:
                    all_candidates[rec.item.id] = rec
            
            total_component_restarts += component_restart_count
            total_nodes_generated += search_stats.nodes_generated
            total_nodes_popped += search_stats.nodes_popped
            total_unique_visited += search_stats.unique_nodes_visited
        
        # Convert to list and sort by score
        merged_recommendations = list(all_candidates.values())
        merged_recommendations.sort(key=lambda r: -r.similarity_score)
        
        # Take top 2× top_k for diversity selection
        recommendations = merged_recommendations[:top_k * 2]
        
        # Aggregate search stats
        search_stats = type(search_stats)(
            nodes_generated=total_nodes_generated,
            nodes_popped=total_nodes_popped,
            unique_nodes_visited=total_unique_visited
        )
        
        logger.info(f"Multi-start GBFS: {len(seeds_by_category)} categories, {len(all_candidates)} unique candidates")

        # Convert Recommendations to (Item, float) tuples for diversity selection
        candidates = [(rec.item, rec.similarity_score) for rec in recommendations]
        
        logger.info(f"=== DEBUG: Before diversity selection ===")
        for i, (item, score) in enumerate(candidates[:10]):
            logger.info(f"  candidate[{i}]: id='{item.id}', title='{item.title}', category='{item.category}', score={score:.4f}")

        # Apply diversity selection (experimental)
        diverse_candidates = DiversitySelector.select_diverse_recommendations(
            candidates, top_k, relevance_threshold=0.2
        )

        # Convert back to Recommendation objects
        # Use adjusted_score as similarity_score for display consistency with ranking
        diverse_recommendations = [
            Recommendation(item=item, similarity_score=adjusted_score, rank=i+1)
            for i, (item, adjusted_score, original_score) in enumerate(diverse_candidates)
        ]
        
        logger.info(f"=== DEBUG: After diversity selection ===")
        for i, (item, adjusted_score, original_score) in enumerate(diverse_candidates[:10]):
            logger.info(f"  diverse[{i}]: id='{item.id}', title='{item.title}', category='{item.category}', adjusted_score={adjusted_score:.4f}, original_score={original_score:.4f}")

        stats.search_time = time.perf_counter() - search_start
        stats.component_restart_count = total_component_restarts
        stats.nodes_generated = total_nodes_generated
        stats.nodes_popped = total_nodes_popped
        stats.unique_nodes_visited = total_unique_visited

        stats.total_time = time.perf_counter() - start_time

        return diverse_recommendations, stats
    
    def recommend_similar_to_item(
        self,
        reference_item_id: str,
        user_id: Optional[str] = None,
        top_k: int = 10
    ) -> Tuple[List[Recommendation], SearchStats]:
        """
        Find items similar to a specific reference item using GBFS.
        
        Args:
            reference_item_id: ID of the item to find similar items for
            user_id: User's ID to exclude their own items
            top_k: Number of recommendations to return
            
        Returns:
            Tuple of (list of recommendations, search statistics)
        """
        start_time = time.perf_counter()
        stats = SearchStats()
        
        # Find reference item
        reference_item = None
        for item in self.items:
            if item.id == reference_item_id:
                reference_item = item
                break
        
        if reference_item is None:
            stats.total_time = time.perf_counter() - start_time
            return [], stats
        
        # Build reference
        reference_text = reference_item.get_combined_text()
        reference_keywords = TextNormalizer.normalize_and_tokenize(reference_text)
        reference_category = AttributeNormalizer.normalize_category(reference_item.category)
        reference_course = AttributeNormalizer.normalize_course(reference_item.course)
        reference_year = AttributeNormalizer.normalize_year(reference_item.year)
        
        # Preprocessing: Apply hard constraints (including same-category constraint)
        preprocessing_start = time.perf_counter()
        eligible_items = self._apply_hard_constraints(
            self.items, user_id, None, None, reference_item_id, reference_category
        )
        
        if not eligible_items:
            stats.preprocessing_time = time.perf_counter() - preprocessing_start
            stats.total_time = time.perf_counter() - start_time
            return [], stats
        
        # Preprocessing: Select seeds (from same-category items only)
        seeds = SeedSelector.select_similar_seeds(
            eligible_items, reference_keywords, reference_category,
            reference_course, reference_year
        )
        
        if not seeds:
            stats.preprocessing_time = time.perf_counter() - preprocessing_start
            stats.total_time = time.perf_counter() - start_time
            return [], stats
        
        # Preprocessing: Build graph
        adjacency, graph_stats = GraphBuilder.build_graph(eligible_items)
        stats.preprocessing_time = time.perf_counter() - preprocessing_start
        
        # Copy graph stats to search stats
        stats.graph_node_count = graph_stats.node_count
        stats.graph_edge_count = graph_stats.edge_count
        stats.graph_average_degree = graph_stats.average_degree
        stats.graph_max_degree = graph_stats.max_degree
        stats.graph_density = graph_stats.graph_density
        stats.graph_connected_component_count = graph_stats.connected_component_count
        
        # Search execution
        search_start = time.perf_counter()
        recommendations, component_restart_count, search_stats = self._gbfs_search(
            adjacency, seeds, eligible_items, reference_keywords, set(), set(), set(),
            reference_category, reference_course, reference_year, top_k, "similar"
        )
        stats.search_time = time.perf_counter() - search_start
        stats.component_restart_count = component_restart_count
        stats.nodes_generated = search_stats.nodes_generated
        stats.nodes_popped = search_stats.nodes_popped
        stats.unique_nodes_visited = search_stats.unique_nodes_visited
        
        stats.total_time = time.perf_counter() - start_time
        
        return recommendations, stats
    
    def _apply_hard_constraints(
        self,
        items: List[Item],
        user_id: Optional[str],
        preferred_type: Optional[ListingType],
        exclude_item_ids: Optional[List[str]],
        reference_item_id: Optional[str],
        category_restriction: Optional[str]
    ) -> List[Item]:
        """
        Apply hard constraints to filter eligible items.
        
        Args:
            items: List of all items
            user_id: User ID to exclude own items
            preferred_type: Preferred listing type
            exclude_item_ids: Item IDs to exclude
            reference_item_id: Reference item ID to exclude
            category_restriction: Category restriction (for similar items)
            
        Returns:
            List of eligible items
        """
        if exclude_item_ids is None:
            exclude_item_ids = []
        
        eligible = []
        for item in items:
            # Status constraint
            if item.status != ItemStatus.ACTIVE:
                continue
            
            # User ownership constraint
            if user_id and item.owner_id == user_id:
                continue
            
            # Reference item exclusion
            if reference_item_id and item.id == reference_item_id:
                continue
            
            # Specific item ID exclusion
            if item.id in exclude_item_ids:
                continue
            
            # Preferred type constraint
            if preferred_type and item.type != preferred_type:
                continue
            
            # Category restriction (for similar items)
            if category_restriction:
                if AttributeNormalizer.normalize_category(item.category) != category_restriction:
                    continue
            
            eligible.append(item)
        
        return eligible
    
    def _gbfs_search(
        self,
        adjacency: Dict[str, List[Item]],
        seeds: List[Item],
        eligible_items: List[Item],
        target_keywords: Set[str],
        saved_keywords: Set[str],
        viewed_keywords: Set[str],
        search_keywords: Set[str],
        target_category: Optional[str],
        target_course: Optional[str],
        target_year: Optional[str],
        top_k: int,
        search_type: str,
        viewed_keyword_sets: Optional[List[Set[str]]] = None
    ) -> Tuple[List[Recommendation], int, SearchStats]:
        """
        Execute GBFS search.

        Uses priority queue ordered by heuristic score with deterministic tie-breaking:
        1. Higher heuristic score
        2. Higher keyword score
        3. Lower item ID (lexicographic)

        Args:
            adjacency: Graph adjacency list
            seeds: Starting seed nodes
            eligible_items: All eligible items
            target_keywords: Target keyword set
            saved_keywords: Saved item keywords
            viewed_keywords: Viewed item keywords
            search_keywords: Search history keywords
            target_category: Target category
            target_course: Target course
            target_year: Target year
            top_k: Number of goals to find
            search_type: "personalized" or "similar"
            viewed_keyword_sets: List of individual viewed item keyword sets

        Returns:
            Tuple of (recommendations, component_restart_count, search_stats)
        """
        logger.info(f"=== DEBUG: _gbfs_search called ===")
        logger.info(f"  seeds: {len(seeds)}")
        logger.info(f"  eligible_items: {len(eligible_items)}")
        logger.info(f"  target_category: {target_category}")
        logger.info(f"  target_course: {target_course}")
        logger.info(f"  target_year: {target_year}")
        logger.info(f"  viewed_keyword_sets count: {len(viewed_keyword_sets) if viewed_keyword_sets else 0}")
        logger.info(f"  search_type: {search_type}")
        logger.info("=== END DEBUG _gbfs_search ===")
        # Initialize
        priority_queue = []
        visited: Set[str] = set()  # Use item_id for visited
        goal_set: Set[str] = set()  # Use item_id for goal_set
        goal_list: List[Recommendation] = []
        component_restart_count = 0
        
        # Search statistics
        stats = SearchStats()
        stats.nodes_generated = 0
        stats.nodes_popped = 0
        stats.unique_nodes_visited = 0
        
        # Create virtual state (use None as virtual state marker)
        virtual_state = None
        
        # Add virtual state to priority queue (use empty string as dummy ID for virtual state)
        heapq.heappush(priority_queue, (-float('inf'), 0, "", virtual_state))
        
        # Main search loop
        while priority_queue and len(goal_list) < top_k:
            # Pop node with highest heuristic (using negative for max-heap)
            neg_h, neg_keyword_score, item_id, current_state = heapq.heappop(priority_queue)
            h = -neg_h
            keyword_score = -neg_keyword_score
            stats.nodes_popped += 1
            
            # Skip if already visited
            if current_state is not None and current_state.id in visited:
                continue
            if current_state is not None:
                visited.add(current_state.id)
                stats.unique_nodes_visited += 1
            
            # If listing (not virtual)
            if current_state is not None:
                if current_state.id not in goal_set:
                    # Calculate heuristic and check relevance
                    item_keywords = TextNormalizer.normalize_and_tokenize(
                        current_state.get_combined_text()
                    )
                    
                    if search_type == "personalized":
                        keyword_score = HeuristicCalculator.calculate_weighted_keyword_score(
                            item_keywords, saved_keywords, viewed_keywords, search_keywords, viewed_keyword_sets
                        )
                        category_score = 1.0 if (
                            target_category and
                            AttributeNormalizer.normalize_category(current_state.category) == target_category
                        ) else 0.0
                        course_score = 1.0 if (
                            target_course and
                            AttributeNormalizer.normalize_course(current_state.course) == target_course
                        ) else 0.0
                        year_score = 1.0 if (target_year and current_state.year == target_year) else 0.0
                        
                        h = HeuristicCalculator.calculate_personalized_heuristic(
                            item_keywords, saved_keywords, viewed_keywords, search_keywords,
                            target_category, current_state.category, target_course,
                            current_state.course, target_year, current_state.year, viewed_keyword_sets
                        )

                        is_relevant = RelevanceChecker.is_personalized_relevant(
                            h * 0.6 / 0.6 if h > 0 else 0,  # keyword_score approximation
                            category_score, course_score, year_score
                        )
                        
                        # Log heuristic calculation for first few items
                        if len(goal_list) < 5 or stats.nodes_popped < 10:
                            logger.info(f"  heuristic for '{current_state.title}' (id={current_state.id}): keyword={keyword_score:.4f}, category={category_score:.4f}, course={course_score:.4f}, year={year_score:.4f}, h={h:.4f}, relevant={is_relevant}")
                    else:  # similar
                        h = HeuristicCalculator.calculate_similar_heuristic(
                            item_keywords, target_keywords, target_course,
                            current_state.course, target_year, current_state.year
                        )
                        course_score = 1.0 if (
                            target_course and 
                            AttributeNormalizer.normalize_course(current_state.course) == target_course
                        ) else 0.0
                        year_score = 1.0 if (target_year and current_state.year == target_year) else 0.0
                        
                        is_relevant = RelevanceChecker.is_similar_relevant(
                            h * 0.6 / 0.6 if h > 0 else 0,  # keyword_score approximation
                            course_score, year_score
                        )
                    
                    if is_relevant:
                        goal_set.add(current_state.id)
                        goal_list.append(Recommendation(
                            item=current_state,
                            similarity_score=h,
                            rank=len(goal_list) + 1
                        ))
            
            # Expand neighbors
            if current_state is not None and current_state.id in adjacency:
                for neighbor in adjacency[current_state.id]:
                    if neighbor.id not in visited:
                        # Calculate heuristic for neighbor
                        neighbor_keywords = TextNormalizer.normalize_and_tokenize(
                            neighbor.get_combined_text()
                        )
                        
                        if search_type == "personalized":
                            neighbor_h = HeuristicCalculator.calculate_personalized_heuristic(
                                neighbor_keywords, saved_keywords, viewed_keywords, search_keywords,
                                target_category, neighbor.category, target_course,
                                neighbor.course, target_year, neighbor.year, viewed_keyword_sets
                            )
                        else:
                            neighbor_h = HeuristicCalculator.calculate_similar_heuristic(
                                neighbor_keywords, target_keywords, target_course,
                                neighbor.course, target_year, neighbor.year
                            )
                        
                        # Calculate keyword_score for tie-breaking
                        neighbor_keyword_score = HeuristicCalculator.calculate_keyword_score(
                            target_keywords, neighbor_keywords
                        )
                        
                        # Push to priority queue (negative for max-heap, tie-break by keyword_score, then ID)
                        heapq.heappush(priority_queue, (
                            -neighbor_h,
                            -neighbor_keyword_score,
                            neighbor.id,
                            neighbor
                        ))
                        stats.nodes_generated += 1
        
        # Component restart for disconnected components
        while len(goal_list) < top_k:
            unvisited_items = [item for item in eligible_items if item.id not in visited]
            if not unvisited_items:
                break
            
            # Select lowest-ID unvisited item as new component root
            new_root = min(unvisited_items, key=lambda x: x.id)
            component_restart_count += 1
            
            # Calculate heuristic for new root
            root_keywords = TextNormalizer.normalize_and_tokenize(
                new_root.get_combined_text()
            )
            
            if search_type == "personalized":
                root_h = HeuristicCalculator.calculate_personalized_heuristic(
                    root_keywords, saved_keywords, viewed_keywords, search_keywords,
                    target_category, new_root.category, target_course,
                    new_root.course, target_year, new_root.year, viewed_keyword_sets
                )
            else:
                root_h = HeuristicCalculator.calculate_similar_heuristic(
                    root_keywords, target_keywords, target_course,
                    new_root.course, target_year, new_root.year
                )
            
            root_keyword_score = HeuristicCalculator.calculate_keyword_score(
                target_keywords, root_keywords
            )
            
            # Push to priority queue
            heapq.heappush(priority_queue, (
                -root_h,
                -root_keyword_score,
                new_root.id,
                new_root
            ))
            stats.nodes_generated += 1
            
            # Continue search from new root
            while priority_queue and len(goal_list) < top_k:
                neg_h, neg_keyword_score, item_id, current_state = heapq.heappop(priority_queue)
                h = -neg_h
                keyword_score = -neg_keyword_score
                stats.nodes_popped += 1
                
                if current_state.id in visited:
                    continue
                visited.add(current_state.id)
                stats.unique_nodes_visited += 1
                
                if current_state.id not in goal_set:
                    # Calculate heuristic and check relevance
                    item_keywords = TextNormalizer.normalize_and_tokenize(
                        current_state.get_combined_text()
                    )
                    
                    if search_type == "personalized":
                        h = HeuristicCalculator.calculate_personalized_heuristic(
                            item_keywords, saved_keywords, viewed_keywords, search_keywords,
                            target_category, current_state.category, target_course,
                            current_state.course, target_year, current_state.year, viewed_keyword_sets
                        )
                        category_score = 1.0 if (
                            target_category and 
                            AttributeNormalizer.normalize_category(current_state.category) == target_category
                        ) else 0.0
                        course_score = 1.0 if (
                            target_course and 
                            AttributeNormalizer.normalize_course(current_state.course) == target_course
                        ) else 0.0
                        year_score = 1.0 if (target_year and current_state.year == target_year) else 0.0
                        
                        is_relevant = RelevanceChecker.is_personalized_relevant(
                            h * 0.6 / 0.6 if h > 0 else 0,
                            category_score, course_score, year_score
                        )
                    else:
                        h = HeuristicCalculator.calculate_similar_heuristic(
                            item_keywords, target_keywords, target_course,
                            current_state.course, target_year, current_state.year
                        )
                        course_score = 1.0 if (
                            target_course and 
                            AttributeNormalizer.normalize_course(current_state.course) == target_course
                        ) else 0.0
                        year_score = 1.0 if (target_year and current_state.year == target_year) else 0.0
                        
                        is_relevant = RelevanceChecker.is_similar_relevant(
                            h * 0.6 / 0.6 if h > 0 else 0,
                            course_score, year_score
                        )
                    
                    if is_relevant:
                        goal_set.add(current_state.id)
                        goal_list.append(Recommendation(
                            item=current_state,
                            similarity_score=h,
                            rank=len(goal_list) + 1
                        ))
                
                # Expand neighbors
                if current_state.id in adjacency:
                    for neighbor in adjacency[current_state.id]:
                        if neighbor.id not in visited:
                            neighbor_keywords = TextNormalizer.normalize_and_tokenize(
                                neighbor.get_combined_text()
                            )
                            
                            if search_type == "personalized":
                                neighbor_h = HeuristicCalculator.calculate_personalized_heuristic(
                                    neighbor_keywords, saved_keywords, viewed_keywords, search_keywords,
                                    target_category, neighbor.category, target_course,
                                    neighbor.course, target_year, neighbor.year
                                )
                            else:
                                neighbor_h = HeuristicCalculator.calculate_similar_heuristic(
                                    neighbor_keywords, target_keywords, target_course,
                                    neighbor.course, target_year, neighbor.year
                                )
                            
                            neighbor_keyword_score = HeuristicCalculator.calculate_keyword_score(
                                target_keywords, neighbor_keywords
                            )
                            
                            heapq.heappush(priority_queue, (
                                -neighbor_h,
                                -neighbor_keyword_score,
                                neighbor.id,
                                neighbor
                            ))
                            stats.nodes_generated += 1
        
        stats.component_restart_count = component_restart_count
        return goal_list, component_restart_count, stats


class BFSRecommender:
    """
    Breadth-First Search Recommender (baseline for comparison).
    """
    
    def __init__(self, items: List[Item]):
        """
        Initialize the BFS recommender with marketplace items.
        
        Args:
            items: List of available marketplace items
        """
        self.items = items
    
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
        exclude_item_ids: Optional[List[str]] = None
    ) -> Tuple[List[Recommendation], SearchStats]:
        """
        Generate recommendations using BFS.
        
        Args:
            Same as GBFSRecommender.recommend
            
        Returns:
            Tuple of (list of recommendations, search statistics)
        """
        start_time = time.perf_counter()
        stats = SearchStats()
        
        # Build target
        target_text = f"{user_interest} {search_history or ''} {viewed_items or ''}"
        target_keywords = TextNormalizer.normalize_and_tokenize(target_text)
        
        # Extract target category from keywords if present
        target_category = None
        for keyword in target_keywords:
            norm_keyword = AttributeNormalizer.normalize_category(keyword)
            if norm_keyword in CATEGORY_ALIASES.values():
                target_category = norm_keyword
                break
        
        target_course = AttributeNormalizer.normalize_course(user_course)
        target_year = AttributeNormalizer.normalize_year(user_year)
        
        # Preprocessing: Apply hard constraints
        preprocessing_start = time.perf_counter()
        eligible_items = self._apply_hard_constraints(
            self.items, user_id, preferred_type, exclude_item_ids, None, None
        )
        
        if not eligible_items:
            stats.preprocessing_time = time.perf_counter() - preprocessing_start
            stats.total_time = time.perf_counter() - start_time
            return [], stats
        
        # Preprocessing: Select seeds (same as GBFS)
        seeds = SeedSelector.select_personalized_seeds(
            eligible_items, target_keywords, target_category, 
            target_course, target_year
        )
        
        if not seeds:
            stats.preprocessing_time = time.perf_counter() - preprocessing_start
            stats.total_time = time.perf_counter() - start_time
            return [], stats
        
        # Preprocessing: Build graph (same as GBFS)
        adjacency, graph_stats = GraphBuilder.build_graph(eligible_items)
        stats.preprocessing_time = time.perf_counter() - preprocessing_start
        
        # Copy graph stats to search stats
        stats.graph_node_count = graph_stats.node_count
        stats.graph_edge_count = graph_stats.edge_count
        stats.graph_average_degree = graph_stats.average_degree
        stats.graph_max_degree = graph_stats.max_degree
        stats.graph_density = graph_stats.graph_density
        stats.graph_connected_component_count = graph_stats.connected_component_count
        
        # Search execution
        search_start = time.perf_counter()
        recommendations, component_restart_count, search_stats = self._bfs_search(
            adjacency, seeds, eligible_items, target_keywords, target_category,
            target_course, target_year, top_k, "personalized"
        )
        stats.search_time = time.perf_counter() - search_start
        stats.component_restart_count = component_restart_count
        stats.nodes_generated = search_stats.nodes_generated
        stats.nodes_popped = search_stats.nodes_popped
        stats.unique_nodes_visited = search_stats.unique_nodes_visited
        
        stats.total_time = time.perf_counter() - start_time
        
        return recommendations, stats
    
    def _apply_hard_constraints(
        self,
        items: List[Item],
        user_id: Optional[str],
        preferred_type: Optional[ListingType],
        exclude_item_ids: Optional[List[str]],
        reference_item_id: Optional[str],
        category_restriction: Optional[str]
    ) -> List[Item]:
        """Apply hard constraints to filter eligible items."""
        if exclude_item_ids is None:
            exclude_item_ids = []
        
        eligible = []
        for item in items:
            if item.status != ItemStatus.ACTIVE:
                continue
            if user_id and item.owner_id == user_id:
                continue
            if reference_item_id and item.id == reference_item_id:
                continue
            if item.id in exclude_item_ids:
                continue
            if preferred_type and item.type != preferred_type:
                continue
            if category_restriction:
                if AttributeNormalizer.normalize_category(item.category) != category_restriction:
                    continue
            eligible.append(item)
        
        return eligible
    
    def _bfs_search(
        self,
        adjacency: Dict[str, List[Item]],
        seeds: List[Item],
        eligible_items: List[Item],
        target_keywords: Set[str],
        target_category: Optional[str],
        target_course: Optional[str],
        target_year: Optional[str],
        top_k: int,
        search_type: str
    ) -> Tuple[List[Recommendation], int, SearchStats]:
        """
        Execute BFS search.
        
        Args:
            Same as _gbfs_search but uses FIFO queue instead of priority queue
            
        Returns:
            Tuple of (recommendations, component_restart_count, search_stats)
        """
        # Initialize
        queue = deque()
        visited: Set[str] = set()  # Use item_id for visited
        goal_set: Set[str] = set()  # Use item_id for goal_set
        goal_list: List[Recommendation] = []
        component_restart_count = 0
        
        # Search statistics
        stats = SearchStats()
        stats.nodes_generated = 0
        stats.nodes_popped = 0
        stats.unique_nodes_visited = 0
        
        # Create virtual state
        virtual_state = None
        
        # Add virtual state to queue
        queue.append(virtual_state)
        
        # Main search loop
        while queue and len(goal_list) < top_k:
            current_state = queue.popleft()
            stats.nodes_popped += 1
            
            if current_state is not None and current_state.id in visited:
                continue
            if current_state is not None:
                visited.add(current_state.id)
                stats.unique_nodes_visited += 1
            
            if current_state is not None:
                if current_state.id not in goal_set:
                    # Calculate heuristic and check relevance
                    item_keywords = TextNormalizer.normalize_and_tokenize(
                        current_state.get_combined_text()
                    )
                    
                    if search_type == "personalized":
                        h = HeuristicCalculator.calculate_personalized_heuristic(
                            item_keywords, saved_keywords, viewed_keywords, search_keywords,
                            target_category, current_state.category, target_course,
                            current_state.course, target_year, current_state.year, viewed_keyword_sets
                        )
                        category_score = 1.0 if (
                            target_category and 
                            AttributeNormalizer.normalize_category(current_state.category) == target_category
                        ) else 0.0
                        course_score = 1.0 if (
                            target_course and 
                            AttributeNormalizer.normalize_course(current_state.course) == target_course
                        ) else 0.0
                        year_score = 1.0 if (target_year and current_state.year == target_year) else 0.0
                        
                        is_relevant = RelevanceChecker.is_personalized_relevant(
                            h * 0.6 / 0.6 if h > 0 else 0,
                            category_score, course_score, year_score
                        )
                    else:
                        h = HeuristicCalculator.calculate_similar_heuristic(
                            item_keywords, target_keywords, target_course,
                            current_state.course, target_year, current_state.year
                        )
                        course_score = 1.0 if (
                            target_course and 
                            AttributeNormalizer.normalize_course(current_state.course) == target_course
                        ) else 0.0
                        year_score = 1.0 if (target_year and current_state.year == target_year) else 0.0
                        
                        is_relevant = RelevanceChecker.is_similar_relevant(
                            h * 0.6 / 0.6 if h > 0 else 0,
                            course_score, year_score
                        )
                    
                    if is_relevant:
                        goal_set.add(current_state.id)
                        goal_list.append(Recommendation(
                            item=current_state,
                            similarity_score=h,
                            rank=len(goal_list) + 1
                        ))
            
            # Expand neighbors
            if current_state is not None and current_state.id in adjacency:
                for neighbor in adjacency[current_state.id]:
                    if neighbor.id not in visited:
                        queue.append(neighbor)
                        stats.nodes_generated += 1
        
        # Component restart (identical to GBFS)
        while len(goal_list) < top_k:
            unvisited_items = [item for item in eligible_items if item.id not in visited]
            if not unvisited_items:
                break
            
            new_root = min(unvisited_items, key=lambda x: x.id)
            component_restart_count += 1
            queue.append(new_root)
            stats.nodes_generated += 1
            
            while queue and len(goal_list) < top_k:
                current_state = queue.popleft()
                stats.nodes_popped += 1
                
                if current_state.id in visited:
                    continue
                visited.add(current_state.id)
                stats.unique_nodes_visited += 1
                
                if current_state.id not in goal_set:
                    item_keywords = TextNormalizer.normalize_and_tokenize(
                        current_state.get_combined_text()
                    )
                    
                    if search_type == "personalized":
                        h = HeuristicCalculator.calculate_personalized_heuristic(
                            item_keywords, saved_keywords, viewed_keywords, search_keywords,
                            target_category, current_state.category, target_course,
                            current_state.course, target_year, current_state.year, viewed_keyword_sets
                        )
                        category_score = 1.0 if (
                            target_category and 
                            AttributeNormalizer.normalize_category(current_state.category) == target_category
                        ) else 0.0
                        course_score = 1.0 if (
                            target_course and 
                            AttributeNormalizer.normalize_course(current_state.course) == target_course
                        ) else 0.0
                        year_score = 1.0 if (target_year and current_state.year == target_year) else 0.0
                        
                        is_relevant = RelevanceChecker.is_personalized_relevant(
                            h * 0.6 / 0.6 if h > 0 else 0,
                            category_score, course_score, year_score
                        )
                    else:
                        h = HeuristicCalculator.calculate_similar_heuristic(
                            item_keywords, target_keywords, target_course,
                            current_state.course, target_year, current_state.year
                        )
                        course_score = 1.0 if (
                            target_course and 
                            AttributeNormalizer.normalize_course(current_state.course) == target_course
                        ) else 0.0
                        year_score = 1.0 if (target_year and current_state.year == target_year) else 0.0
                        
                        is_relevant = RelevanceChecker.is_similar_relevant(
                            h * 0.6 / 0.6 if h > 0 else 0,
                            course_score, year_score
                        )
                    
                    if is_relevant:
                        goal_set.add(current_state.id)
                        goal_list.append(Recommendation(
                            item=current_state,
                            similarity_score=h,
                            rank=len(goal_list) + 1
                        ))
                
                if current_state.id in adjacency:
                    for neighbor in adjacency[current_state.id]:
                        if neighbor.id not in visited:
                            queue.append(neighbor)
                            stats.nodes_generated += 1
        
        stats.component_restart_count = component_restart_count
        return goal_list, component_restart_count, stats
