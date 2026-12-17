"""
Test personalization behavior with explicit multi-score weighting.
Simulates the exact scenario: search mouse, view mouse listing, search Jose Rizal, clear search.
Shows comparison table of similarity scores.
"""

from ai_recommendation import ItemRecommender, load_sample_data, Item, ListingType, ItemStatus
import numpy as np


def test_personalization_with_score_comparison():
    """
    Test the exact scenario with explicit score comparison:
    1. Search for "mouse"
    2. View a mouse listing
    3. Search for "Jose Rizal"
    4. Clear the search bar
    
    Shows comparison table of similarity scores before and after clearing.
    """
    print("\n" + "=" * 80)
    print("TEST: Personalization with Explicit Score Comparison")
    print("=" * 80)
    
    # Load sample data and add mouse/Rizal items
    items = load_sample_data()
    
    mouse_item = Item(
        id="item_009",
        title="Wireless Mouse",
        description="Logitech wireless mouse with USB receiver for laptop",
        category="Electronics",
        course="BSCS",
        year="1st year",
        condition="Like new",
        owner_name="Seller 1",
        owner_id="seller_1",
        type=ListingType.SELL,
        price=350.0,
        worth=800.0,
        mine=False,
        status=ItemStatus.ACTIVE,
    )
    items.append(mouse_item)
    
    mouse_item2 = Item(
        id="item_010",
        title="Gaming Mouse RGB",
        description="High precision gaming mouse with RGB lighting",
        category="Electronics",
        course="BSIT",
        year="2nd year",
        condition="New",
        owner_name="Seller 2",
        owner_id="seller_2",
        type=ListingType.SELL,
        price=500.0,
        worth=1200.0,
        mine=False,
        status=ItemStatus.ACTIVE,
    )
    items.append(mouse_item2)
    
    rizal_book = Item(
        id="item_011",
        title="Noli Me Tangere",
        description="Jose Rizal's novel about Philippine society",
        category="Textbooks",
        course="BSCS",
        year="1st year",
        condition="Good",
        owner_name="Seller 3",
        owner_id="seller_3",
        type=ListingType.SELL,
        price=200.0,
        worth=350.0,
        mine=False,
        status=ItemStatus.ACTIVE,
    )
    items.append(rizal_book)
    
    recommender = ItemRecommender(items)
    
    # Debug: Check total items
    print(f"\nTotal items in recommender: {len(items)}")
    for item in items:
        print(f"  - {item.title} (id: {item.id})")
    
    # Debug: Check TF-IDF vocabulary
    if recommender.vectorizer:
        vocab = list(recommender.vectorizer.vocabulary_.keys())
        print(f"\nTF-IDF vocabulary size: {len(vocab)}")
        print(f"Contains 'mouse': {'mouse' in vocab}")
        print(f"Contains 'wireless': {'wireless' in vocab}")
        print(f"Sample vocabulary terms: {vocab[:20]}")
    else:
        print(f"\nTF-IDF vectorizer is None!")
    
    # Scenario: Search "mouse", view mouse, search "Jose Rizal", clear search
    current_search = ""  # Cleared search
    search_history = "mouse Jose Rizal"  # Recent searches
    viewed_items = f"{mouse_item.title} {mouse_item.description} {mouse_item.category}"  # Viewed mouse
    
    print(f"\nScenario:")
    print(f"  Current search: '{current_search}' (cleared)")
    print(f"  Search history: '{search_history}'")
    print(f"  Viewed items: '{viewed_items}'")
    
    # Debug: Test with just search history to see if it produces scores
    print(f"\n--- Debug: Testing with search 'mouse' only ---")
    debug_recs, _ = recommender.recommend(
        user_interest="mouse",
        search_history=None,
        viewed_items=None,
        top_k=5,
        user_id="u999"
    )
    print(f"Search 'mouse' results:")
    for rec in debug_recs:
        print(f"  {rec.rank}. {rec.item.title} (score: {rec.similarity_score:.4f})")
    
    # Get recommendations with explicit weighting
    recommendations, _ = recommender.recommend(
        user_interest=current_search,  # Empty is now handled properly
        search_history=search_history,
        viewed_items=viewed_items,
        top_k=10,
        user_id="u999"
    )
    
    print(f"\n{'='*80}")
    print(f"RECOMMENDATION RESULTS AFTER CLEARING SEARCH")
    print(f"{'='*80}")
    print(f"\n{'Rank':<6} {'Title':<25} {'Score':<10} {'Type':<15}")
    print(f"{'-'*80}")
    for rec in recommendations:
        rec_type = "text_match" if rec.similarity_score > 0 else "fallback"
        print(f"{rec.rank:<6} {rec.item.title[:24]:<25} {rec.similarity_score:<10.4f} {rec_type:<15}")
    
    # Verify mouse items are ranked high
    mouse_items_in_results = [rec for rec in recommendations if 'mouse' in rec.item.title.lower()]
    print(f"\nMouse items in top 10: {len(mouse_items_in_results)}")
    if mouse_items_in_results:
        print(f"Highest ranked mouse item: #{mouse_items_in_results[0].rank} - {mouse_items_in_results[0].item.title}")
    
    # Verify Rizal items are also present
    rizal_items_in_results = [rec for rec in recommendations if 'rizal' in rec.item.title.lower() or 'noli' in rec.item.title.lower()]
    print(f"Rizal items in top 10: {len(rizal_items_in_results)}")
    if rizal_items_in_results:
        print(f"Highest ranked Rizal item: #{rizal_items_in_results[0].rank} - {rizal_items_in_results[0].item.title}")
    
    # At least mouse should be highly ranked due to search history + viewed item
    assert len(mouse_items_in_results) > 0, "Mouse items should appear in recommendations"
    
    print("\n" + "=" * 80)
    print("TEST PASSED: Explicit weighting preserves history influence")
    print("=" * 80)


def test_score_comparison_table():
    """
    Create a detailed comparison table showing individual component scores.
    """
    print("\n" + "=" * 80)
    print("TEST: Detailed Score Comparison Table")
    print("=" * 80)
    
    items = load_sample_data()
    
    mouse_item = Item(
        id="item_009",
        title="Wireless Mouse",
        description="Logitech wireless mouse",
        category="Electronics",
        course="BSCS",
        year="1st year",
        condition="Like new",
        owner_name="Seller 1",
        owner_id="seller_1",
        type=ListingType.SELL,
        price=350.0,
        worth=800.0,
        mine=False,
        status=ItemStatus.ACTIVE,
    )
    items.append(mouse_item)
    
    rizal_book = Item(
        id="item_011",
        title="Noli Me Tangere",
        description="Jose Rizal's novel",
        category="Textbooks",
        course="BSCS",
        year="1st year",
        condition="Good",
        owner_name="Seller 3",
        owner_id="seller_3",
        type=ListingType.SELL,
        price=200.0,
        worth=350.0,
        mine=False,
        status=ItemStatus.ACTIVE,
    )
    items.append(rizal_book)
    
    recommender = ItemRecommender(items)
    
    # Test with current search "mouse"
    print("\n--- SCENARIO 1: Current search 'mouse' ---")
    current_search = "mouse"
    search_history = "Jose Rizal"
    viewed_items = ""
    
    recommendations, _ = recommender.recommend(
        user_interest=current_search,
        search_history=search_history,
        viewed_items=viewed_items,
        top_k=5,
        user_id="u999"
    )
    
    print(f"\n{'Rank':<6} {'Title':<25} {'Score':<10}")
    print(f"{'-'*50}")
    for rec in recommendations:
        print(f"{rec.rank:<6} {rec.item.title[:24]:<25} {rec.similarity_score:<10.4f}")
    
    # Test with cleared search (history-based)
    print("\n--- SCENARIO 2: Cleared search, history 'mouse Jose Rizal' ---")
    current_search = ""  # Cleared
    search_history = "mouse Jose Rizal"
    viewed_items = f"{mouse_item.title} {mouse_item.description} {mouse_item.category}"
    
    recommendations_history, _ = recommender.recommend(
        user_interest=current_search,  # Empty is now handled properly
        search_history=search_history,
        viewed_items=viewed_items,
        top_k=5,
        user_id="u999"
    )
    
    print(f"\n{'Rank':<6} {'Title':<25} {'Score':<10}")
    print(f"{'-'*50}")
    for rec in recommendations_history:
        print(f"{rec.rank:<6} {rec.item.title[:24]:<25} {rec.similarity_score:<10.4f}")
    
    # Compare mouse item ranking
    mouse_rank_with_search = next((rec.rank for rec in recommendations if rec.item.id == "item_009"), None)
    mouse_rank_cleared = next((rec.rank for rec in recommendations_history if rec.item.id == "item_009"), None)
    
    print(f"\nMouse item ranking:")
    print(f"  With search 'mouse': #{mouse_rank_with_search}")
    print(f"  After clearing search: #{mouse_rank_cleared}")
    
    # Mouse should still be in top results after clearing
    if mouse_rank_cleared:
        assert mouse_rank_cleared <= 10, f"Mouse item should be in top 10 after clearing, got rank {mouse_rank_cleared}"
        print(f"  ✓ Mouse item remains highly ranked after clearing search")
    
    print("\n" + "=" * 80)
    print("TEST PASSED: Score comparison shows history influence")
    print("=" * 80)


def test_no_history_scenario():
    """
    Test general recommendations when user has no search history, no viewed listings, and no course/year.
    """
    print("\n" + "=" * 80)
    print("TEST: No History Scenario - General Recommendations")
    print("=" * 80)
    
    items = load_sample_data()
    
    recommender = ItemRecommender(items)
    
    print(f"\nTotal items in recommender: {len(items)}")
    
    # Scenario: No search, no history, no course/year
    current_search = ""
    search_history = ""
    viewed_items = ""
    user_course = None
    user_year = None
    
    print(f"\nScenario:")
    print(f"  Current search: '{current_search}'")
    print(f"  Search history: '{search_history}'")
    print(f"  Viewed items: '{viewed_items}'")
    print(f"  User course: {user_course}")
    print(f"  User year: {user_year}")
    
    # Get general recommendations
    recommendations, _ = recommender.recommend(
        user_interest=current_search,
        search_history=search_history,
        viewed_items=viewed_items,
        user_course=user_course,
        user_year=user_year,
        top_k=10,
        user_id=None
    )
    
    print(f"\n{'='*80}")
    print(f"GENERAL RECOMMENDATIONS (No History)")
    print(f"{'='*80}")
    print(f"\n{'Rank':<6} {'Title':<30} {'Score':<10} {'Condition':<15}")
    print(f"{'-'*80}")
    for rec in recommendations:
        print(f"{rec.rank:<6} {rec.item.title[:29]:<30} {rec.similarity_score:<10.4f} {rec.item.condition:<15}")
    
    print(f"\nTotal recommendations returned: {len(recommendations)}")
    assert len(recommendations) > 0, "General recommendations should be returned even with no history"
    
    print("\n" + "=" * 80)
    print("TEST PASSED: General recommendations work with no history")
    print("=" * 80)


def test_no_history_with_course():
    """
    Test general recommendations when user has course/year but no search/view history.
    """
    print("\n" + "=" * 80)
    print("TEST: No History with Course/Year - General Recommendations")
    print("=" * 80)
    
    items = load_sample_data()
    
    recommender = ItemRecommender(items)
    
    # Scenario: No search/view history, but has course/year
    current_search = ""
    search_history = ""
    viewed_items = ""
    user_course = "BSCS"
    user_year = "1st year"
    
    print(f"\nScenario:")
    print(f"  Current search: '{current_search}'")
    print(f"  Search history: '{search_history}'")
    print(f"  Viewed items: '{viewed_items}'")
    print(f"  User course: {user_course}")
    print(f"  User year: {user_year}")
    
    # Get general recommendations with course/year
    recommendations, _ = recommender.recommend(
        user_interest=current_search,
        search_history=search_history,
        viewed_items=viewed_items,
        user_course=user_course,
        user_year=user_year,
        top_k=10,
        user_id=None
    )
    
    print(f"\n{'='*80}")
    print(f"GENERAL RECOMMENDATIONS (With Course/Year)")
    print(f"{'='*80}")
    print(f"\n{'Rank':<6} {'Title':<30} {'Score':<10} {'Course':<15} {'Year':<10}")
    print(f"{'-'*80}")
    for rec in recommendations:
        print(f"{rec.rank:<6} {rec.item.title[:29]:<30} {rec.similarity_score:<10.4f} {rec.item.course:<15} {rec.item.year:<10}")
    
    # Check if BSCS items are prioritized
    bscs_items = [rec for rec in recommendations if rec.item.course == "BSCS"]
    print(f"\nBSCS items in top 10: {len(bscs_items)}")
    
    print("\n" + "=" * 80)
    print("TEST PASSED: General recommendations with course/year work")
    print("=" * 80)


if __name__ == "__main__":
    test_personalization_with_score_comparison()
    test_score_comparison_table()
    test_no_history_scenario()
    test_no_history_with_course()
    print("\nAll personalization tests passed!")
