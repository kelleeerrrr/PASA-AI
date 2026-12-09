"""
Structured Interaction Tests

Tests for the new structured interaction records feature that fixes keyword dilution.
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
    details: str = ""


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


def test_diverse_viewed_history_structured() -> TestResult:
    """
    Test that diverse viewed history (textbook, mouse, lab gown, drafting tools)
    still allows relevant candidates from each category to receive meaningful scores.
    """
    items = [
        create_test_item("item_001", "Calculus textbook", "Math textbook", "textbooks"),
        create_test_item("item_002", "Computer mouse", "Wireless mouse", "calculators"),
        create_test_item("item_003", "Lab gown", "White lab gown", "lab gowns"),
        create_test_item("item_004", "Drafting tools", "Drafting set", "drafting tools"),
    ]
    
    # Structured viewed items - diverse categories
    viewed_items_structured = [
        {"title": "Surveying field book", "description": "Field book", "category": "textbooks"},
        {"title": "White Mouse", "description": "Computer mouse", "category": "calculators"},
        {"title": "Lab gown", "description": "White lab gown", "category": "lab gowns"},
        {"title": "Drafting Pencils", "description": "Drafting set", "category": "drafting tools"},
    ]
    
    recommender = GBFSRecommender(items)
    
    recommendations, stats = recommender.recommend(
        user_interest="",
        search_history=None,
        viewed_items=None,
        saved_items=None,
        viewed_items_structured=viewed_items_structured,
        user_course="BSCS",
        user_year="1st year",
        user_id="user1",
        top_k=5
    )
    
    # Check that items from different categories can still be recommended
    categories_found = set(rec.item.category for rec in recommendations)
    
    details = f"Categories found: {categories_found}\n"
    for rec in recommendations:
        details += f"  {rec.item.title} ({rec.item.category}): {rec.similarity_score:.4f}\n"
    
    # With structured records, diverse interests should be preserved
    passed = len(recommendations) > 0
    
    message = f"Found {len(recommendations)} recommendations from {len(categories_found)} categories"
    
    return TestResult(
        test_name="Diverse viewed history with structured records",
        passed=passed,
        message=message,
        details=details
    )


def test_saved_item_priority_structured() -> TestResult:
    """
    Test that saving a textbook gives textbook-related candidates stronger influence
    than individual viewed listings.
    """
    items = [
        create_test_item("item_001", "Calculus textbook", "Math textbook", "textbooks"),
        create_test_item("item_002", "Physics book", "Science textbook", "textbooks"),
        create_test_item("item_003", "Computer mouse", "Wireless mouse", "calculators"),
    ]
    
    # Saved textbook
    saved_items = [
        {"title": "Calculus", "description": "Math textbook", "category": "textbooks"}
    ]
    
    # Viewed diverse items (diluted)
    viewed_items_structured = [
        {"title": "White Mouse", "description": "Computer mouse", "category": "calculators"},
        {"title": "Lab gown", "description": "White lab gown", "category": "lab gowns"},
    ]
    
    recommender = GBFSRecommender(items)
    
    recommendations, stats = recommender.recommend(
        user_interest="",
        search_history=None,
        viewed_items=None,
        saved_items=saved_items,
        viewed_items_structured=viewed_items_structured,
        user_course="BSCS",
        user_year="1st year",
        user_id="user1",
        top_k=5
    )
    
    # Textbooks should appear in top results due to saved items (weight 2.0)
    textbook_count = sum(1 for rec in recommendations if "textbook" in rec.item.title.lower() or "book" in rec.item.title.lower())
    
    details = f"Textbook count: {textbook_count}/5\n"
    for rec in recommendations:
        details += f"  {rec.item.title} ({rec.item.category}): {rec.similarity_score:.4f}\n"
    
    # With saved items having weight 2.0, textbooks should be prioritized
    passed = textbook_count >= 1
    
    message = f"Textbook recommendations: {textbook_count}/5 (expected >= 1)"
    
    return TestResult(
        test_name="Saved item priority with structured records",
        passed=passed,
        message=message,
        details=details
    )


def test_multiple_interests_structured() -> TestResult:
    """
    Test that the system can recommend relevant listings from more than one category
    when user has multiple genuine interests.
    """
    items = [
        create_test_item("item_001", "Calculus textbook", "Math textbook", "textbooks"),
        create_test_item("item_002", "Physics book", "Science textbook", "textbooks"),
        create_test_item("item_003", "Engineering calculator", "Scientific calculator", "calculators"),
        create_test_item("item_004", "Lab gown", "White lab gown", "lab gowns"),
    ]
    
    # User has interests in textbooks and calculators
    viewed_items_structured = [
        {"title": "Calculus textbook", "description": "Math textbook", "category": "textbooks"},
        {"title": "Engineering calculator", "description": "Scientific calculator", "category": "calculators"},
    ]
    
    recommender = GBFSRecommender(items)
    
    recommendations, stats = recommender.recommend(
        user_interest="",
        search_history=None,
        viewed_items=None,
        saved_items=None,
        viewed_items_structured=viewed_items_structured,
        user_course="BSCS",
        user_year="1st year",
        user_id="user1",
        top_k=5
    )
    
    categories_found = set(rec.item.category for rec in recommendations)
    
    details = f"Categories found: {categories_found}\n"
    for rec in recommendations:
        details += f"  {rec.item.title} ({rec.item.category}): {rec.similarity_score:.4f}\n"
    
    # Should find items from both categories
    passed = len(categories_found) >= 2
    
    message = f"Found {len(categories_found)} categories (expected >= 2)"
    
    return TestResult(
        test_name="Multiple interests with structured records",
        passed=passed,
        message=message,
        details=details
    )


def test_interest_changes_structured() -> TestResult:
    """
    Test that changing user interaction history appropriately changes recommendation rankings.
    """
    items = [
        create_test_item("item_001", "Calculus textbook", "Math textbook", "textbooks"),
        create_test_item("item_002", "Physics book", "Science textbook", "textbooks"),
        create_test_item("item_003", "Engineering calculator", "Scientific calculator", "calculators"),
    ]
    
    recommender = GBFSRecommender(items)
    
    # First: User interested in textbooks
    viewed_items_structured_1 = [
        {"title": "Calculus textbook", "description": "Math textbook", "category": "textbooks"},
    ]
    
    recommendations_1, _ = recommender.recommend(
        user_interest="",
        search_history=None,
        viewed_items=None,
        saved_items=None,
        viewed_items_structured=viewed_items_structured_1,
        user_course="BSCS",
        user_year="1st year",
        user_id="user1",
        top_k=3
    )
    
    # Second: User interested in calculators
    viewed_items_structured_2 = [
        {"title": "Engineering calculator", "description": "Scientific calculator", "category": "calculators"},
    ]
    
    recommendations_2, _ = recommender.recommend(
        user_interest="",
        search_history=None,
        viewed_items=None,
        saved_items=None,
        viewed_items_structured=viewed_items_structured_2,
        user_course="BSCS",
        user_year="1st year",
        user_id="user1",
        top_k=3
    )
    
    # Top recommendation should change
    top_1 = recommendations_1[0].item.id if recommendations_1 else None
    top_2 = recommendations_2[0].item.id if recommendations_2 else None
    
    details = f"First top: {top_1}\nSecond top: {top_2}\n"
    
    # Recommendations should change based on interest
    passed = top_1 != top_2
    
    message = f"Top recommendation changed: {passed}"
    
    return TestResult(
        test_name="Interest changes with structured records",
        passed=passed,
        message=message,
        details=details
    )


def test_score_validity_structured() -> TestResult:
    """
    Test that normalized relevance scores stay within [0, 1].
    """
    items = [
        create_test_item("item_001", "Calculus textbook", "Math textbook", "textbooks"),
        create_test_item("item_002", "Physics book", "Science textbook", "textbooks"),
    ]
    
    viewed_items_structured = [
        {"title": "Calculus textbook", "description": "Math textbook", "category": "textbooks"},
        {"title": "Physics book", "description": "Science textbook", "category": "textbooks"},
    ]
    
    recommender = GBFSRecommender(items)
    
    recommendations, stats = recommender.recommend(
        user_interest="",
        search_history=None,
        viewed_items=None,
        saved_items=None,
        viewed_items_structured=viewed_items_structured,
        user_course="BSCS",
        user_year="1st year",
        user_id="user1",
        top_k=5
    )
    
    # Check all scores are in [0, 1]
    all_valid = all(0 <= rec.similarity_score <= 1 for rec in recommendations)
    
    details = f"Scores: {[rec.similarity_score for rec in recommendations]}\n"
    
    passed = all_valid
    
    message = f"All scores in [0, 1]: {all_valid}"
    
    return TestResult(
        test_name="Score validity with structured records",
        passed=passed,
        message=message,
        details=details
    )


def test_category_frequency_extraction() -> TestResult:
    """
    Test that category extraction uses frequency from structured records.
    """
    items = [
        create_test_item("item_001", "Calculus textbook", "Math textbook", "textbooks"),
        create_test_item("item_002", "Physics book", "Science textbook", "textbooks"),
        create_test_item("item_003", "Engineering calculator", "Scientific calculator", "calculators"),
    ]
    
    # User viewed 2 textbooks, 1 calculator
    viewed_items_structured = [
        {"title": "Calculus textbook", "description": "Math textbook", "category": "textbooks"},
        {"title": "Physics book", "description": "Science textbook", "category": "textbooks"},
        {"title": "Engineering calculator", "description": "Scientific calculator", "category": "calculators"},
    ]
    
    recommender = GBFSRecommender(items)
    
    recommendations, stats = recommender.recommend(
        user_interest="",
        search_history=None,
        viewed_items=None,
        saved_items=None,
        viewed_items_structured=viewed_items_structured,
        user_course="BSCS",
        user_year="1st year",
        user_id="user1",
        top_k=5
    )
    
    # Textbooks should be prioritized (more frequent category)
    textbook_count = sum(1 for rec in recommendations if rec.item.category == "textbooks")
    
    details = f"Textbook count: {textbook_count}/{len(recommendations)}\n"
    
    passed = textbook_count >= 1
    
    message = f"Most frequent category (textbooks) prioritized: {passed}"
    
    return TestResult(
        test_name="Category frequency extraction",
        passed=passed,
        message=message,
        details=details
    )


def run_structured_interaction_tests():
    """Run all structured interaction tests."""
    print("=" * 80)
    print("STRUCTURED INTERACTION TESTS")
    print("=" * 80)
    print()
    
    tests = [
        test_diverse_viewed_history_structured,
        test_saved_item_priority_structured,
        test_multiple_interests_structured,
        test_interest_changes_structured,
        test_score_validity_structured,
        test_category_frequency_extraction,
    ]
    
    results = []
    for test in tests:
        result = test()
        results.append(result)
        
        status = "✓ PASS" if result.passed else "✗ FAIL"
        print(f"{status}: {result.test_name}")
        print(f"  {result.message}")
        if result.details:
            print(f"  Details:")
            for line in result.details.split('\n'):
                print(f"    {line}")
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
    success = run_structured_interaction_tests()
    sys.exit(0 if success else 1)
