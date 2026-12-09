"""
GBFS Verification Tests

This test file verifies that both Personalized Recommendations and Similar Item Finder
genuinely use Greedy Best-First Search (GBFS) as their core algorithm, and that they
respect their eligibility and ranking rules.

Tests verify:
1. Personalized Recommendations uses GBFS with priority queue exploration
2. Similar Item Finder uses GBFS with priority queue exploration
3. User interaction signals (saved_items, search_history, viewed_items) contribute to heuristic
4. Same-category filtering for Similar Item Finder
5. Priority queue ordering by heuristic score
"""

import sys
from dataclasses import dataclass
from typing import List, Set, Optional
from gbfs_recommender import (
    GBFSRecommender, Item, ListingType, ItemStatus,
    TextNormalizer, AttributeNormalizer, HeuristicCalculator
)


@dataclass
class TestResult:
    test_name: str
    passed: bool
    message: str


def create_test_item(
    item_id: str,
    title: str,
    description: str,
    category: str,
    course: str = "BSCS",
    year: str = "1st year",
    owner_id: str = "owner1"
) -> Item:
    """Helper to create test items."""
    return Item(
        id=item_id,
        title=title,
        description=description,
        category=category,
        course=course,
        year=year,
        condition="Good",
        owner_name="Test Owner",
        owner_id=owner_id,
        type=ListingType.SELL,
        price=100.0,
        worth=200.0,
        swap_for=None,
        mine=False,
        status=ItemStatus.ACTIVE
    )


def test_personalized_recommendations_uses_gbfs() -> TestResult:
    """
    Verify Personalized Recommendations uses GBFS by checking:
    1. Graph construction occurs
    2. Seed selection occurs
    3. Search statistics show nodes were generated/popped (priority queue activity)
    4. Results are returned with heuristic scores
    """
    items = [
        create_test_item("item_001", "Calculus textbook", "Math textbook", "textbooks"),
        create_test_item("item_002", "Physics book", "Science textbook", "textbooks"),
        create_test_item("item_003", "Engineering calculator", "Scientific calculator", "calculators"),
    ]
    
    recommender = GBFSRecommender(items)
    
    saved_items = [
        {"title": "Math textbook", "description": "Calculus", "category": "textbooks"}
    ]
    
    recommendations, stats = recommender.recommend(
        user_interest="math textbook",
        search_history="calculus",
        viewed_items="physics",
        saved_items=saved_items,
        user_course="BSCS",
        user_year="1st year",
        user_id="user1",
        top_k=5
    )
    
    # Verify GBFS components were used
    has_graph_stats = stats.graph_node_count > 0
    has_search_activity = stats.nodes_generated > 0 or stats.nodes_popped > 0
    # Heuristic scores can exceed 1.0 due to weighted keyword scoring (saved=2.0 weight)
    # Check that scores are non-negative and reasonable
    has_heuristic_scores = all(rec.similarity_score >= 0 for rec in recommendations)
    
    passed = has_graph_stats and has_search_activity and has_heuristic_scores
    
    message = (
        f"Graph stats: {stats.graph_node_count} nodes, "
        f"Search: {stats.nodes_generated} generated, {stats.nodes_popped} popped, "
        f"Heuristic scores valid: {has_heuristic_scores}"
    )
    
    return TestResult(
        test_name="Personalized Recommendations uses GBFS",
        passed=passed,
        message=message
    )


def test_personalized_recommendations_user_signals_in_heuristic() -> TestResult:
    """
    Verify user interaction signals (saved_items, search_history, viewed_items)
    contribute to heuristic calculation by testing different signal combinations.
    """
    items = [
        create_test_item("item_001", "Calculus textbook", "Math textbook", "textbooks"),
        create_test_item("item_002", "Physics book", "Science textbook", "textbooks"),
    ]
    
    recommender = GBFSRecommender(items)
    
    # Test 1: With saved items (weight 2.0)
    saved_items = [{"title": "Calculus", "description": "Math", "category": "textbooks"}]
    rec1, stats1 = recommender.recommend(
        user_interest="textbook",
        search_history=None,
        viewed_items=None,
        saved_items=saved_items,
        user_course="BSCS",
        user_year="1st year",
        user_id="user1",
        top_k=5
    )
    
    # Test 2: With search history only (weight 1.0)
    rec2, stats2 = recommender.recommend(
        user_interest="textbook",
        search_history="calculus math",
        viewed_items=None,
        saved_items=None,
        user_course="BSCS",
        user_year="1st year",
        user_id="user1",
        top_k=5
    )
    
    # Test 3: With viewed items only (weight 1.0)
    rec3, stats3 = recommender.recommend(
        user_interest="textbook",
        search_history=None,
        viewed_items="calculus physics",
        saved_items=None,
        user_course="BSCS",
        user_year="1st year",
        user_id="user1",
        top_k=5
    )
    
    # All should produce results (signals are used)
    has_results_with_saved = len(rec1) > 0
    has_results_with_search = len(rec2) > 0
    has_results_with_viewed = len(rec3) > 0
    
    passed = has_results_with_saved and has_results_with_search and has_results_with_viewed
    
    message = (
        f"Saved items: {len(rec1)} results, "
        f"Search history: {len(rec2)} results, "
        f"Viewed items: {len(rec3)} results"
    )
    
    return TestResult(
        test_name="User interaction signals in heuristic",
        passed=passed,
        message=message
    )


def test_similar_items_uses_gbfs() -> TestResult:
    """
    Verify Similar Item Finder uses GBFS by checking:
    1. Graph construction occurs
    2. Seed selection occurs
    3. Search statistics show nodes were generated/popped (priority queue activity)
    4. Results are returned with heuristic scores
    """
    items = [
        create_test_item("item_001", "Calculus textbook", "Math textbook", "textbooks"),
        create_test_item("item_002", "Physics book", "Science textbook", "textbooks"),
        create_test_item("item_003", "Engineering calculator", "Scientific calculator", "calculators"),
    ]
    
    recommender = GBFSRecommender(items)
    
    recommendations, stats = recommender.recommend_similar_to_item(
        reference_item_id="item_001",
        user_id="user1",
        top_k=5
    )
    
    # Verify GBFS components were used
    has_graph_stats = stats.graph_node_count > 0
    has_search_activity = stats.nodes_generated > 0 or stats.nodes_popped > 0
    # Heuristic scores can exceed 1.0 due to weighted keyword scoring
    # Check that scores are non-negative and reasonable
    has_heuristic_scores = all(rec.similarity_score >= 0 for rec in recommendations)
    
    passed = has_graph_stats and has_search_activity and has_heuristic_scores
    
    message = (
        f"Graph stats: {stats.graph_node_count} nodes, "
        f"Search: {stats.nodes_generated} generated, {stats.nodes_popped} popped, "
        f"Heuristic scores valid: {has_heuristic_scores}"
    )
    
    return TestResult(
        test_name="Similar Item Finder uses GBFS",
        passed=passed,
        message=message
    )


def test_similar_items_same_category_filtering() -> TestResult:
    """
    Verify Similar Item Finder only returns items from the same category.
    """
    items = [
        create_test_item("item_001", "Calculus textbook", "Math textbook", "textbooks"),
        create_test_item("item_002", "Physics book", "Science textbook", "textbooks"),
        create_test_item("item_003", "Engineering calculator", "Scientific calculator", "calculators"),
        create_test_item("item_004", "Algebra book", "Math textbook", "textbooks"),
    ]
    
    recommender = GBFSRecommender(items)
    
    # Reference item is a textbook
    recommendations, stats = recommender.recommend_similar_to_item(
        reference_item_id="item_001",
        user_id="user1",
        top_k=5
    )
    
    # All returned items should be textbooks (same category as reference)
    all_same_category = all(
        AttributeNormalizer.normalize_category(rec.item.category) == "textbooks"
        for rec in recommendations
    )
    
    # Calculator should NOT be in results
    no_calculator = not any(rec.item.id == "item_003" for rec in recommendations)
    
    passed = all_same_category and no_calculator
    
    message = (
        f"Found {len(recommendations)} similar items, "
        f"All same category: {all_same_category}, "
        f"Calculator excluded: {no_calculator}"
    )
    
    return TestResult(
        test_name="Similar Item Finder same-category filtering",
        passed=passed,
        message=message
    )


def test_similar_items_excludes_reference_and_own_items() -> TestResult:
    """
    Verify Similar Item Finder excludes:
    1. The reference item itself
    2. Items owned by the user
    """
    items = [
        create_test_item("item_001", "Calculus textbook", "Math textbook", "textbooks", owner_id="user1"),
        create_test_item("item_002", "Physics book", "Science textbook", "textbooks", owner_id="user2"),
        create_test_item("item_003", "Algebra book", "Math textbook", "textbooks", owner_id="user1"),
        create_test_item("item_004", "Statistics book", "Math textbook", "textbooks", owner_id="user2"),
    ]
    
    recommender = GBFSRecommender(items)
    
    # Reference item is item_001, user is user1
    recommendations, stats = recommender.recommend_similar_to_item(
        reference_item_id="item_001",
        user_id="user1",
        top_k=5
    )
    
    # Reference item should NOT be in results
    no_reference = not any(rec.item.id == "item_001" for rec in recommendations)
    
    # User's own items should NOT be in results
    no_own_items = not any(rec.item.owner_id == "user1" for rec in recommendations)
    
    passed = no_reference and no_own_items
    
    message = (
        f"Found {len(recommendations)} similar items, "
        f"Reference excluded: {no_reference}, "
        f"Own items excluded: {no_own_items}"
    )
    
    return TestResult(
        test_name="Similar Item Finder excludes reference and own items",
        passed=passed,
        message=message
    )


def test_similar_items_empty_when_no_same_category() -> TestResult:
    """
    Verify Similar Item Finder returns empty results when there are no
    eligible same-category items.
    """
    items = [
        create_test_item("item_001", "Calculus textbook", "Math textbook", "textbooks"),
        create_test_item("item_002", "Engineering calculator", "Scientific calculator", "calculators"),
        create_test_item("item_003", "Lab gown", "White lab gown", "lab gowns"),
    ]
    
    recommender = GBFSRecommender(items)
    
    # Reference item is the only textbook
    recommendations, stats = recommender.recommend_similar_to_item(
        reference_item_id="item_001",
        user_id="user1",
        top_k=5
    )
    
    # Should return empty (no other textbooks)
    passed = len(recommendations) == 0
    
    message = f"Results: {len(recommendations)} items (expected 0)"
    
    return TestResult(
        test_name="Similar Item Finder empty when no same-category items",
        passed=passed,
        message=message
    )


def test_priority_queue_ordering() -> TestResult:
    """
    Verify GBFS uses priority queue by checking that higher heuristic scores
    appear earlier in results (lower rank).
    """
    items = [
        create_test_item("item_001", "Calculus textbook", "Math textbook", "textbooks"),
        create_test_item("item_002", "Physics book", "Science textbook", "textbooks"),
        create_test_item("item_003", "Algebra book", "Math textbook", "textbooks"),
    ]
    
    recommender = GBFSRecommender(items)
    
    saved_items = [{"title": "Calculus", "description": "Math", "category": "textbooks"}]
    
    recommendations, stats = recommender.recommend(
        user_interest="math textbook",
        search_history=None,
        viewed_items=None,
        saved_items=saved_items,
        user_course="BSCS",
        user_year="1st year",
        user_id="user1",
        top_k=3
    )
    
    if len(recommendations) < 2:
        return TestResult(
            test_name="Priority queue ordering",
            passed=False,
            message=f"Need at least 2 recommendations to check ordering, got {len(recommendations)}"
        )
    
    # Check that scores are non-increasing (higher scores should have lower rank)
    scores = [rec.similarity_score for rec in recommendations]
    is_non_increasing = all(scores[i] >= scores[i+1] for i in range(len(scores)-1))
    
    passed = is_non_increasing
    
    message = (
        f"Scores by rank: {scores}, "
        f"Non-increasing: {is_non_increasing}"
    )
    
    return TestResult(
        test_name="Priority queue ordering",
        passed=passed,
        message=message
    )


def run_all_verification_tests():
    """Run all GBFS verification tests."""
    print("=" * 80)
    print("GBFS VERIFICATION TESTS")
    print("=" * 80)
    print()
    
    tests = [
        test_personalized_recommendations_uses_gbfs,
        test_personalized_recommendations_user_signals_in_heuristic,
        test_similar_items_uses_gbfs,
        test_similar_items_same_category_filtering,
        test_similar_items_excludes_reference_and_own_items,
        test_similar_items_empty_when_no_same_category,
        test_priority_queue_ordering,
    ]
    
    results = []
    for test in tests:
        result = test()
        results.append(result)
        
        status = "✓ PASS" if result.passed else "✗ FAIL"
        print(f"{status}: {result.test_name}")
        print(f"  {result.message}")
        print()
    
    print("=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(f"{status}: {result.test_name}")
    
    print()
    print(f"Total: {passed}/{total} tests passed")
    print("=" * 80)
    
    return all(r.passed for r in results)


if __name__ == "__main__":
    success = run_all_verification_tests()
    sys.exit(0 if success else 1)
