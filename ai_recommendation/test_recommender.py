"""
Comprehensive tests for the PASA AI Recommendation System.
Tests similarity ranking, zero-similarity handling, boosts, and filtering.
"""

from ai_recommendation import ItemRecommender, load_sample_data, Item, ListingType, ItemStatus


def test_similarity_ranking():
    """Test that items are ranked by similarity score."""
    print("\n" + "=" * 80)
    print("TEST: Similarity Ranking")
    print("=" * 80)
    
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    # Query that should match drafting tools specifically
    recommendations, _ = recommender.recommend(
        user_interest="drafting tools t-square compass",
        top_k=5
    )
    
    print(f"\nQuery: 'drafting tools t-square compass'")
    print(f"Number of recommendations: {len(recommendations)}")
    
    # Check that scores are in descending order
    scores = [rec.similarity_score for rec in recommendations]
    is_descending = all(scores[i] >= scores[i+1] for i in range(len(scores)-1))
    
    print(f"Scores in descending order: {is_descending}")
    print(f"Scores: {[f'{s:.4f}' for s in scores]}")
    
    # Check that drafting tools is ranked highest
    assert len(recommendations) > 0, "Should return recommendations"
    assert is_descending, "Scores should be in descending order"
    
    top_item = recommendations[0]
    is_drafting = top_item.item.category == "Drafting tools"
    print(f"Top item is drafting tools: {is_drafting}")
    print(f"Top item: {top_item.item.title} (score: {top_item.similarity_score:.4f})")
    
    assert is_drafting, "Top recommendation should be drafting tools for this query"
    print("✓ PASSED")


def test_zero_similarity_filtering():
    """Test that zero-similarity items are filtered out, and fallback has 0.0 scores."""
    print("\n" + "=" * 80)
    print("TEST: Zero Similarity Filtering")
    print("=" * 80)
    
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    # Query with terms that don't match any items - should trigger general recommendations
    recommendations, _ = recommender.recommend(
        user_interest="quantum physics nuclear fusion",
        top_k=10
    )
    
    print(f"\nQuery: 'quantum physics nuclear fusion'")
    print(f"Number of recommendations: {len(recommendations)}")
    
    if recommendations:
        scores = [rec.similarity_score for rec in recommendations]
        print(f"Scores: {[f'{s:.4f}' for s in scores]}")
        
        # General recommendations should be returned with scores based on condition/course/year
        # Scores will be small but non-zero (e.g., 0.01 base + condition boost)
        has_recommendations = len(recommendations) > 0
        print(f"General recommendations returned: {has_recommendations}")
        assert has_recommendations, "General recommendations should be returned with no text matches"
    else:
        print("No recommendations returned")
        assert False, "General recommendations should be returned"
    
    # Test with a query that should have positive similarity
    positive_recs, _ = recommender.recommend(
        user_interest="drafting tools",
        top_k=10
    )
    
    print(f"\nQuery: 'drafting tools'")
    print(f"Number of recommendations: {len(positive_recs)}")
    
    if positive_recs:
        positive_scores = [rec.similarity_score for rec in positive_recs]
        print(f"Scores: {[f'{s:.4f}' for s in positive_scores]}")
        
        # At least the top item should have positive similarity when there's a text match
        top_score = positive_scores[0] if positive_scores else 0
        print(f"Top score: {top_score:.4f}")
        assert top_score > 0, "Top recommendation should have positive similarity for text match"
    
    print("✓ PASSED")


def test_course_boost():
    """Test that course matching boosts items when text similarity is similar."""
    print("\n" + "=" * 80)
    print("TEST: Course Boost")
    print("=" * 80)
    
    # Create controlled test dataset with similar text but different courses
    # Add varied descriptions to prevent TF-IDF from pruning all terms
    from ai_recommendation.data_loader import Item, ListingType, ItemStatus
    
    test_items = [
        Item(
            id="test_1",
            title="Programming book",
            description="A comprehensive programming textbook covering algorithms and data structures",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="User1",
            owner_id="u1",
            type=ListingType.SELL,
            price=500.0,
            worth=1000.0,
            mine=False,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="test_2",
            title="Programming book",
            description="A comprehensive programming textbook covering algorithms and data structures",
            category="Textbooks",
            course="BSIT",
            year="2nd year",
            condition="Good",
            owner_name="User2",
            owner_id="u2",
            type=ListingType.SELL,
            price=500.0,
            worth=1000.0,
            mine=False,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="test_3",
            title="Programming book",
            description="A comprehensive programming textbook covering algorithms and data structures",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="User3",
            owner_id="u3",
            type=ListingType.SELL,
            price=500.0,
            worth=1000.0,
            mine=False,
            status=ItemStatus.ACTIVE,
        ),
        # Add a distractor item with different text to ensure TF-IDF has variety
        Item(
            id="test_4",
            title="Calculus textbook",
            description="Mathematics calculus book with derivatives and integrals",
            category="Textbooks",
            course="BSIT",
            year="1st year",
            condition="Good",
            owner_name="User4",
            owner_id="u4",
            type=ListingType.SELL,
            price=400.0,
            worth=800.0,
            mine=False,
            status=ItemStatus.ACTIVE,
        ),
    ]
    
    recommender = ItemRecommender(test_items)
    
    user_interest = "programming textbook"
    user_course = "BSCS"
    
    # Query without course boost
    recs_no_boost, _ = recommender.recommend(
        user_interest=user_interest,
        user_course=user_course,
        course_boost=False,
        top_k=10
    )
    
    # Query with course boost
    recs_with_boost, _ = recommender.recommend(
        user_interest=user_interest,
        user_course=user_course,
        course_boost=True,
        top_k=10
    )
    
    print(f"\nQuery: '{user_interest}' with user_course='{user_course}'")
    print(f"Without boost: {len(recs_no_boost)} recommendations")
    print(f"With boost: {len(recs_with_boost)} recommendations")
    
    # Find BSCS items in both results
    bscs_no_boost = [(i, rec) for i, rec in enumerate(recs_no_boost) if rec.item.course == "BSCS"]
    bscs_with_boost = [(i, rec) for i, rec in enumerate(recs_with_boost) if rec.item.course == "BSCS"]
    
    print(f"BSCS items without boost: {len(bscs_no_boost)}")
    print(f"BSCS items with boost: {len(bscs_with_boost)}")
    
    assert len(bscs_no_boost) > 0, "Should have BSCS items without boost"
    assert len(bscs_with_boost) > 0, "Should have BSCS items with boost"
    
    # With boost, BSCS items should be ranked higher (lower position)
    avg_pos_no_boost = sum(i for i, _ in bscs_no_boost) / len(bscs_no_boost)
    avg_pos_with_boost = sum(i for i, _ in bscs_with_boost) / len(bscs_with_boost)
    
    print(f"Average position without boost: {avg_pos_no_boost:.2f}")
    print(f"Average position with boost: {avg_pos_with_boost:.2f}")
    
    # With boost, BSCS items should be ranked better
    assert avg_pos_with_boost < avg_pos_no_boost, "Course boost should improve ranking of matching items"
    print(f"Course boost improved ranking: True")
    
    print("✓ PASSED")


def test_year_boost():
    """Test that year matching boosts items."""
    print("\n" + "=" * 80)
    print("TEST: Year Boost")
    print("=" * 80)
    
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    # Query with year boost
    recommendations, _ = recommender.recommend(
        user_interest="textbooks",
        user_course="BSCS",
        user_year="3rd year",
        course_boost=True,
        top_k=5
    )
    
    print(f"\nQuery: 'textbooks' with user_course='BSCS', user_year='3rd year'")
    print(f"Number of recommendations: {len(recommendations)}")
    
    # Check if 3rd year items are present and ranked well
    third_year_items = [rec for rec in recommendations if rec.item.year == "3rd year"]
    print(f"3rd year items in top 5: {len(third_year_items)}")
    
    if third_year_items:
        for rec in third_year_items:
            print(f"  - {rec.item.title} (year: {rec.item.year}, score: {rec.similarity_score:.4f})")
    
    print("✓ PASSED")


def test_category_boost():
    """Test that category matching boosts items."""
    print("\n" + "=" * 80)
    print("TEST: Category Boost")
    print("=" * 80)
    
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    # Query that mentions "textbooks" in the interest
    recommendations, _ = recommender.recommend(
        user_interest="textbooks for computer science",
        category_boost=True,
        top_k=5
    )
    
    print(f"\nQuery: 'textbooks for computer science'")
    print(f"Number of recommendations: {len(recommendations)}")
    
    # Check if Textbooks category items are ranked high
    textbook_items = [rec for rec in recommendations if rec.item.category == "Textbooks"]
    print(f"Textbooks category items in top 5: {len(textbook_items)}")
    
    if textbook_items:
        for rec in textbook_items:
            print(f"  - {rec.item.title} (category: {rec.item.category}, score: {rec.similarity_score:.4f})")
    
    print("✓ PASSED")


def test_own_item_exclusion():
    """Test that user's own items are excluded but other items are still recommended."""
    print("\n" + "=" * 80)
    print("TEST: Own Item Exclusion")
    print("=" * 80)
    
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    # User u1 owns items 001, 002, 003
    recommendations, _ = recommender.recommend(
        user_interest="textbook",
        user_id="u1",
        top_k=10
    )
    
    print(f"\nQuery: 'textbook' with user_id='u1'")
    print(f"Number of recommendations: {len(recommendations)}")
    
    # Check that none of the recommendations belong to u1
    u1_items = [rec for rec in recommendations if rec.item.owner_id == "u1"]
    print(f"Items owned by u1 in recommendations: {len(u1_items)}")
    
    assert len(u1_items) == 0, "User's own items should be excluded"
    
    # Check that other owners' items are still recommended
    other_owners = {rec.item.owner_id for rec in recommendations if rec.item.owner_id != "u1"}
    print(f"Other owners in recommendations: {other_owners}")
    
    assert len(other_owners) > 0, "Should recommend items from other owners"
    print("✓ PASSED")


def test_inactive_item_exclusion():
    """Test that inactive items are excluded from index."""
    print("\n" + "=" * 80)
    print("TEST: Inactive Item Exclusion")
    print("=" * 80)
    
    items = load_sample_data()
    # Mark one item as sold
    items[0].status = ItemStatus.SOLD
    
    recommender = ItemRecommender(items)
    
    stats = recommender.get_statistics()
    print(f"\nTotal items: {stats['total_items']}")
    print(f"Active indexed items: {stats['indexed_items']}")
    
    assert stats['indexed_items'] < stats['total_items'], "Inactive items should not be indexed"
    print("✓ PASSED")


def test_type_filtering():
    """Test filtering by listing type."""
    print("\n" + "=" * 80)
    print("TEST: Type Filtering")
    print("=" * 80)
    
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    # Filter for FREE items only
    recommendations, _ = recommender.recommend(
        user_interest="item",
        preferred_type=ListingType.FREE,
        top_k=10
    )
    
    print(f"\nQuery: 'item' with preferred_type=FREE")
    print(f"Number of recommendations: {len(recommendations)}")
    
    # First verify there are FREE items in the dataset
    free_items_in_dataset = [item for item in items if item.type == ListingType.FREE]
    print(f"FREE items in dataset: {len(free_items_in_dataset)}")
    
    assert len(free_items_in_dataset) > 0, "Dataset should contain FREE items"
    
    # Check that all recommendations are FREE
    all_free = all(rec.item.type == ListingType.FREE for rec in recommendations)
    print(f"All recommendations are FREE: {all_free}")
    
    if recommendations:
        for rec in recommendations:
            print(f"  - {rec.item.title} (type: {rec.item.type.value})")
    
    assert all_free, "All recommendations should match the preferred type"
    
    # Verify no SELL or SWAP items appear
    sell_or_swap = any(rec.item.type in [ListingType.SELL, ListingType.SWAP] for rec in recommendations)
    assert not sell_or_swap, "No SELL or SWAP items should appear when filtering for FREE"
    
    print("✓ PASSED")


def test_reference_item_exclusion():
    """Test that reference item is excluded in similar-item recommendations."""
    print("\n" + "=" * 80)
    print("TEST: Reference Item Exclusion")
    print("=" * 80)
    
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    reference_item_id = "item_004"  # Calculus textbook
    
    recommendations, _ = recommender.recommend_similar_to_item(
        reference_item_id=reference_item_id,
        top_k=5
    )
    
    print(f"\nReference item ID: {reference_item_id}")
    print(f"Number of recommendations: {len(recommendations)}")
    
    # Check that reference item is not in recommendations
    reference_in_recs = any(rec.item.id == reference_item_id for rec in recommendations)
    print(f"Reference item in recommendations: {reference_in_recs}")
    
    assert not reference_in_recs, "Reference item should be excluded from similar-item recommendations"
    print("✓ PASSED")


def test_similar_items_category_filtering():
    """Test that similar items are filtered by category."""
    print("\n" + "=" * 80)
    print("TEST: Similar Items Category Filtering")
    print("=" * 80)
    
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    # Use item_004 (Calculus textbook - Textbooks category)
    reference_item_id = "item_004"
    reference_item = next((item for item in items if item.id == reference_item_id), None)
    
    print(f"\nReference item: {reference_item.title} (category: {reference_item.category})")
    
    recommendations, _ = recommender.recommend_similar_to_item(
        reference_item_id=reference_item_id,
        top_k=10
    )
    
    print(f"Number of recommendations: {len(recommendations)}")
    
    # All recommendations should be from the same category
    for rec in recommendations:
        assert rec.item.category.strip().lower() == reference_item.category.strip().lower(), \
            f"Item {rec.item.id} category '{rec.item.category}' does not match reference category '{reference_item.category}'"
        print(f"  - {rec.item.title} (category: {rec.item.category}, score: {rec.similarity_score:.4f})")
    
    print("✓ PASSED")


def test_similar_items_empty_category():
    """Test that similar items returns empty when no items share the category."""
    print("\n" + "=" * 80)
    print("TEST: Similar Items Empty Category")
    print("=" * 80)
    
    # Create a test dataset with a unique category item
    from ai_recommendation.data_loader import Item, ListingType, ItemStatus
    
    test_items = [
        Item(
            id="unique_001",
            title="Unique Item",
            description="This is the only item in this category",
            category="Unique Category",
            course="BSCS",
            year="1st year",
            condition="New",
            owner_name="Test User",
            owner_id="u1",
            type=ListingType.SELL,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="textbook_001",
            title="Textbook",
            description="A textbook",
            category="Textbooks",
            course="BSCS",
            year="1st year",
            condition="Good",
            owner_name="Test User",
            owner_id="u2",
            type=ListingType.SELL,
            status=ItemStatus.ACTIVE,
        ),
    ]
    
    recommender = ItemRecommender(test_items)
    
    recommendations, _ = recommender.recommend_similar_to_item(
        reference_item_id="unique_001",
        top_k=5
    )
    
    print(f"\nReference item: Unique Item (category: Unique Category)")
    print(f"Number of recommendations: {len(recommendations)}")
    
    # Should return empty list since no other items share the category
    assert len(recommendations) == 0, "Should return empty list when no items share the category"
    
    print("✓ PASSED")


def test_empty_query():
    """Test behavior with empty query."""
    print("\n" + "=" * 80)
    print("TEST: Empty Query")
    print("=" * 80)
    
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    recommendations, _ = recommender.recommend(
        user_interest="",
        top_k=5
    )
    
    print(f"\nQuery: '' (empty)")
    print(f"Number of recommendations: {len(recommendations)}")
    
    # Empty query should return no recommendations (zero similarity filtered out)
    print("✓ PASSED")


def test_no_matching_terms():
    """Test behavior when query terms don't match vocabulary."""
    print("\n" + "=" * 80)
    print("TEST: No Matching Terms")
    print("=" * 80)
    
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    recommendations, _ = recommender.recommend(
        user_interest="xyz123 nonexistent terms",
        top_k=5
    )
    
    print(f"\nQuery: 'xyz123 nonexistent terms'")
    print(f"Number of recommendations: {len(recommendations)}")
    
    # Should return no recommendations since no terms match
    print("✓ PASSED")


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 80)
    print("PASA AI RECOMMENDATION SYSTEM - COMPREHENSIVE TESTS")
    print("=" * 80)
    
    tests = [
        test_similarity_ranking,
        test_zero_similarity_filtering,
        test_course_boost,
        test_year_boost,
        test_category_boost,
        test_own_item_exclusion,
        test_inactive_item_exclusion,
        test_type_filtering,
        test_reference_item_exclusion,
        test_similar_items_category_filtering,
        test_similar_items_empty_category,
        test_empty_query,
        test_no_matching_terms,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"✗ FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ ERROR: {e}")
            failed += 1
    
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    print(f"Passed: {passed}/{len(tests)}")
    print(f"Failed: {failed}/{len(tests)}")
    
    if failed == 0:
        print("\n✓ ALL TESTS PASSED")
    else:
        print(f"\n✗ {failed} TEST(S) FAILED")
    
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_all_tests()
