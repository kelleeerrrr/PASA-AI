"""
Boundary and No-Solution Test Cases for GBFS/BFS

Tests edge cases:
- Query with no relevant items
- Query with all items relevant
- Single-item catalog
- Empty eligible items after constraints
- No seeds selected
- Disconnected graph with insufficient reachable items
"""

try:
    from ai_recommendation.gbfs_recommender import GBFSRecommender, BFSRecommender, Recommendation, SearchStats
    from ai_recommendation.data_loader import Item, ListingType, ItemStatus
except ImportError:
    from gbfs_recommender import GBFSRecommender, BFSRecommender, Recommendation, SearchStats
    from data_loader import Item, ListingType, ItemStatus


def test_no_relevant_items():
    """Test query with no relevant items in catalog."""
    print("\n" + "=" * 80)
    print("TEST: Query with no relevant items")
    print("=" * 80)
    
    # Create catalog with only textbooks
    items = [
        Item(
            id="item_001",
            title="Calculus textbook",
            description="Math textbook",
            category="Textbooks",
            course="BSCS",
            year="1st year",
            condition="Good",
            owner_name="Student A",
            type=ListingType.SELL,
            price=100.0,
            worth=200.0,
        ),
        Item(
            id="item_002",
            title="Physics textbook",
            description="Science textbook",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Student B",
            type=ListingType.SELL,
            price=150.0,
            worth=300.0,
        ),
    ]
    
    gbfs = GBFSRecommender(items)
    bfs = BFSRecommender(items)
    
    # Query for calculators (no calculators in catalog)
    query = "scientific calculator"
    
    print(f"Catalog: {len(items)} textbooks")
    print(f"Query: '{query}'")
    
    gbfs_recs, gbfs_stats = gbfs.recommend(user_interest=query, top_k=5)
    bfs_recs, bfs_stats = bfs.recommend(user_interest=query, top_k=5)
    
    print(f"\nGBFS: {len(gbfs_recs)} recommendations")
    print(f"BFS:  {len(bfs_recs)} recommendations")
    print(f"Expected: 0 recommendations (no relevant items)")
    
    return len(gbfs_recs) == 0 and len(bfs_recs) == 0


def test_all_items_relevant():
    """Test query where all items are relevant."""
    print("\n" + "=" * 80)
    print("TEST: Query with all items relevant")
    print("=" * 80)
    
    # Create catalog with only calculators
    items = [
        Item(
            id="item_001",
            title="Casio fx-991EX",
            description="Scientific calculator",
            category="Calculators",
            course="BSCS",
            year="1st year",
            condition="Good",
            owner_name="Student A",
            type=ListingType.SELL,
            price=100.0,
            worth=200.0,
        ),
        Item(
            id="item_002",
            title="Texas Instruments TI-84",
            description="Graphing calculator",
            category="Calculators",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Student B",
            type=ListingType.SELL,
            price=150.0,
            worth=300.0,
        ),
    ]
    
    gbfs = GBFSRecommender(items)
    bfs = BFSRecommender(items)
    
    # Query for calculators (all items are calculators)
    query = "scientific calculator"
    
    print(f"Catalog: {len(items)} calculators")
    print(f"Query: '{query}'")
    
    gbfs_recs, gbfs_stats = gbfs.recommend(user_interest=query, top_k=5)
    bfs_recs, bfs_stats = bfs.recommend(user_interest=query, top_k=5)
    
    print(f"\nGBFS: {len(gbfs_recs)} recommendations")
    print(f"BFS:  {len(bfs_recs)} recommendations")
    print(f"Expected: 2 recommendations (all items)")
    
    return len(gbfs_recs) == 2 and len(bfs_recs) == 2


def test_single_item_catalog():
    """Test with single-item catalog."""
    print("\n" + "=" * 80)
    print("TEST: Single-item catalog")
    print("=" * 80)
    
    items = [
        Item(
            id="item_001",
            title="Calculus textbook",
            description="Math textbook",
            category="Textbooks",
            course="BSCS",
            year="1st year",
            condition="Good",
            owner_name="Student A",
            type=ListingType.SELL,
            price=100.0,
            worth=200.0,
        ),
    ]
    
    gbfs = GBFSRecommender(items)
    bfs = BFSRecommender(items)
    
    query = "calculus textbook"
    
    print(f"Catalog: {len(items)} item")
    print(f"Query: '{query}'")
    
    gbfs_recs, gbfs_stats = gbfs.recommend(user_interest=query, top_k=5)
    bfs_recs, bfs_stats = bfs.recommend(user_interest=query, top_k=5)
    
    print(f"\nGBFS: {len(gbfs_recs)} recommendations")
    print(f"BFS:  {len(bfs_recs)} recommendations")
    print(f"Expected: 1 recommendation (single item)")
    
    return len(gbfs_recs) == 1 and len(bfs_recs) == 1


def test_empty_eligible_items():
    """Test with no eligible items after hard constraints."""
    print("\n" + "=" * 80)
    print("TEST: No eligible items after hard constraints")
    print("=" * 80)
    
    items = [
        Item(
            id="item_001",
            title="Calculus textbook",
            description="Math textbook",
            category="Textbooks",
            course="BSCS",
            year="1st year",
            condition="Good",
            owner_name="Student A",
            owner_id="u1",
            type=ListingType.SELL,
            price=100.0,
            worth=200.0,
        ),
    ]
    
    gbfs = GBFSRecommender(items)
    bfs = BFSRecommender(items)
    
    # Exclude the only item
    query = "calculus textbook"
    exclude_item_ids = ["item_001"]
    
    print(f"Catalog: {len(items)} item")
    print(f"Query: '{query}'")
    print(f"Exclude: {exclude_item_ids}")
    
    gbfs_recs, gbfs_stats = gbfs.recommend(user_interest=query, top_k=5, exclude_item_ids=exclude_item_ids)
    bfs_recs, bfs_stats = bfs.recommend(user_interest=query, top_k=5, exclude_item_ids=exclude_item_ids)
    
    print(f"\nGBFS: {len(gbfs_recs)} recommendations")
    print(f"BFS:  {len(bfs_recs)} recommendations")
    print(f"Expected: 0 recommendations (all items excluded)")
    
    return len(gbfs_recs) == 0 and len(bfs_recs) == 0


def test_no_seeds():
    """Test with no seeds selected (items don't match query)."""
    print("\n" + "=" * 80)
    print("TEST: No seeds selected")
    print("=" * 80)
    
    # Items that don't match the query at all
    items = [
        Item(
            id="item_001",
            title="PE uniform",
            description="Physical education uniform",
            category="Uniforms",
            course="BSCS",
            year="1st year",
            condition="Good",
            owner_name="Student A",
            type=ListingType.SELL,
            price=100.0,
            worth=200.0,
        ),
        Item(
            id="item_002",
            title="Lab gown",
            description="Laboratory gown",
            category="Lab gowns",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Student B",
            type=ListingType.SELL,
            price=150.0,
            worth=300.0,
        ),
    ]
    
    gbfs = GBFSRecommender(items)
    bfs = BFSRecommender(items)
    
    # Query for calculators (no calculators, no matching keywords)
    query = "scientific calculator"
    
    print(f"Catalog: {len(items)} items (uniforms, lab gowns)")
    print(f"Query: '{query}'")
    
    gbfs_recs, gbfs_stats = gbfs.recommend(user_interest=query, top_k=5)
    bfs_recs, bfs_stats = bfs.recommend(user_interest=query, top_k=5)
    
    print(f"\nGBFS: {len(gbfs_recs)} recommendations")
    print(f"BFS:  {len(bfs_recs)} recommendations")
    print(f"Expected: 0 recommendations (no seeds)")
    
    return len(gbfs_recs) == 0 and len(bfs_recs) == 0


def main():
    """Run all boundary and no-solution tests."""
    print("\n" + "=" * 80)
    print("BOUNDARY AND NO-SOLUTION TEST CASES")
    print("=" * 80)
    
    tests = [
        ("No relevant items", test_no_relevant_items),
        ("All items relevant", test_all_items_relevant),
        ("Single-item catalog", test_single_item_catalog),
        ("Empty eligible items", test_empty_eligible_items),
        ("No seeds selected", test_no_seeds),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            passed = test_func()
            results.append((test_name, passed))
            print(f"\n{'PASS' if passed else 'FAIL'}: {test_name}")
        except Exception as e:
            results.append((test_name, False))
            print(f"\nERROR: {test_name} - {e}")
    
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    for test_name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"{status}: {test_name}")
    
    passed_count = sum(1 for _, passed in results if passed)
    print(f"\nTotal: {passed_count}/{len(results)} tests passed")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
