"""
Tests for evaluation metrics: F1@K, NDCG@K, and Hit Rate@K.
"""

try:
    from evaluation import RecommendationEvaluator
    from data_loader import Item, ListingType, ItemStatus
    from recommender import Recommendation
except ImportError:
    # Handle running from different contexts
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    from evaluation import RecommendationEvaluator
    from data_loader import Item, ListingType, ItemStatus
    from recommender import Recommendation


def test_f1_at_k_perfect():
    """Test F1@K with perfect ranking (all relevant)."""
    print("\n" + "=" * 80)
    print("TEST: F1@K - Perfect Ranking")
    print("=" * 80)
    
    # Create mock recommendations (all relevant)
    items = [
        Item(id="1", title="Item 1", description="Description", category="A", course="BSCS", year="1st year", 
             condition="Good", owner_name="User", owner_id="u1", status=ItemStatus.ACTIVE),
        Item(id="2", title="Item 2", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u2", status=ItemStatus.ACTIVE),
        Item(id="3", title="Item 3", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u3", status=ItemStatus.ACTIVE),
    ]
    
    from recommender import Recommendation
    recommendations = [
        Recommendation(item=items[0], similarity_score=0.9, rank=1),
        Recommendation(item=items[1], similarity_score=0.8, rank=2),
        Recommendation(item=items[2], similarity_score=0.7, rank=3),
    ]
    
    relevant_items = {"1", "2", "3"}
    
    evaluator = RecommendationEvaluator(None)
    
    # Test K=3 (all relevant)
    f1_3 = evaluator.f1_at_k(recommendations, relevant_items, 3)
    print(f"F1@3 (all relevant): {f1_3:.4f}")
    assert f1_3 == 1.0, "F1@3 should be 1.0 when all items are relevant"
    
    # Test K=2 (2/3 relevant in top 2, but 3 total relevant)
    # precision@2 = 2/2 = 1.0, recall@2 = 2/3 = 0.667, F1 = 0.8
    f1_2 = evaluator.f1_at_k(recommendations, relevant_items, 2)
    print(f"F1@2 (2/3 total relevant): {f1_2:.4f}")
    expected_f1 = 2 * (1.0 * 2/3) / (1.0 + 2/3)
    assert abs(f1_2 - expected_f1) < 0.01, f"F1@2 should be approximately {expected_f1:.4f}"
    
    print("✓ PASSED")


def test_f1_at_k_none_relevant():
    """Test F1@K with no relevant items."""
    print("\n" + "=" * 80)
    print("TEST: F1@K - None Relevant")
    print("=" * 80)
    
    items = [
        Item(id="1", title="Item 1", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u1", status=ItemStatus.ACTIVE),
        Item(id="2", title="Item 2", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u2", status=ItemStatus.ACTIVE),
    ]
    
    from recommender import Recommendation
    recommendations = [
        Recommendation(item=items[0], similarity_score=0.9, rank=1),
        Recommendation(item=items[1], similarity_score=0.8, rank=2),
    ]
    
    relevant_items = set()  # Empty set
    
    evaluator = RecommendationEvaluator(None)
    
    f1_2 = evaluator.f1_at_k(recommendations, relevant_items, 2)
    print(f"F1@2 (no relevant items): {f1_2:.4f}")
    assert f1_2 == 0.0, "F1@K should be 0.0 when no relevant items exist"
    
    print("✓ PASSED")


def test_f1_at_k_partial():
    """Test F1@K with partial relevance."""
    print("\n" + "=" * 80)
    print("TEST: F1@K - Partial Relevance")
    print("=" * 80)
    
    items = [
        Item(id="1", title="Item 1", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u1", status=ItemStatus.ACTIVE),
        Item(id="2", title="Item 2", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u2", status=ItemStatus.ACTIVE),
        Item(id="3", title="Item 3", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u3", status=ItemStatus.ACTIVE),
    ]
    
    from recommender import Recommendation
    recommendations = [
        Recommendation(item=items[0], similarity_score=0.9, rank=1),
        Recommendation(item=items[1], similarity_score=0.8, rank=2),
        Recommendation(item=items[2], similarity_score=0.7, rank=3),
    ]
    
    # Only items 1 and 2 are relevant
    relevant_items = {"1", "2"}
    
    evaluator = RecommendationEvaluator(None)
    
    # For K=2: 2/2 relevant = precision 1.0, 2/2 relevant = recall 1.0, F1 = 1.0
    f1_2 = evaluator.f1_at_k(recommendations, relevant_items, 2)
    print(f"F1@2 (2/2 relevant): {f1_2:.4f}")
    assert f1_2 == 1.0, "F1@2 should be 1.0 when all top 2 are relevant"
    
    # For K=3: 2/3 relevant = precision 0.667, 2/2 relevant = recall 1.0, F1 = 0.8
    f1_3 = evaluator.f1_at_k(recommendations, relevant_items, 3)
    print(f"F1@3 (2/3 relevant): {f1_3:.4f}")
    expected_f1 = 2 * (2/3 * 1.0) / (2/3 + 1.0)
    assert abs(f1_3 - expected_f1) < 0.01, f"F1@3 should be approximately {expected_f1:.4f}"
    
    print("✓ PASSED")


def test_hit_rate_at_k_hit():
    """Test Hit Rate@K when at least one relevant item is in top K."""
    print("\n" + "=" * 80)
    print("TEST: Hit Rate@K - Hit")
    print("=" * 80)
    
    items = [
        Item(id="1", title="Item 1", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u1", status=ItemStatus.ACTIVE),
        Item(id="2", title="Item 2", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u2", status=ItemStatus.ACTIVE),
        Item(id="3", title="Item 3", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u3", status=ItemStatus.ACTIVE),
    ]
    
    from recommender import Recommendation
    recommendations = [
        Recommendation(item=items[0], similarity_score=0.9, rank=1),
        Recommendation(item=items[1], similarity_score=0.8, rank=2),
        Recommendation(item=items[2], similarity_score=0.7, rank=3),
    ]
    
    # Item 1 is relevant
    relevant_items = {"1"}
    
    evaluator = RecommendationEvaluator(None)
    
    # Should hit at K=1, K=2, K=3
    hit_1 = evaluator.hit_rate_at_k(recommendations, relevant_items, 1)
    hit_2 = evaluator.hit_rate_at_k(recommendations, relevant_items, 2)
    hit_3 = evaluator.hit_rate_at_k(recommendations, relevant_items, 3)
    
    print(f"Hit Rate@1: {hit_1:.4f}")
    print(f"Hit Rate@2: {hit_2:.4f}")
    print(f"Hit Rate@3: {hit_3:.4f}")
    
    assert hit_1 == 1.0, "Hit Rate@1 should be 1.0"
    assert hit_2 == 1.0, "Hit Rate@2 should be 1.0"
    assert hit_3 == 1.0, "Hit Rate@3 should be 1.0"
    
    print("✓ PASSED")


def test_hit_rate_at_k_miss():
    """Test Hit Rate@K when no relevant items are in top K."""
    print("\n" + "=" * 80)
    print("TEST: Hit Rate@K - Miss")
    print("=" * 80)
    
    items = [
        Item(id="1", title="Item 1", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u1", status=ItemStatus.ACTIVE),
        Item(id="2", title="Item 2", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u2", status=ItemStatus.ACTIVE),
    ]
    
    from recommender import Recommendation
    recommendations = [
        Recommendation(item=items[0], similarity_score=0.9, rank=1),
        Recommendation(item=items[1], similarity_score=0.8, rank=2),
    ]
    
    # Item 3 is relevant but not in recommendations
    relevant_items = {"3"}
    
    evaluator = RecommendationEvaluator(None)
    
    hit_2 = evaluator.hit_rate_at_k(recommendations, relevant_items, 2)
    print(f"Hit Rate@2 (no relevant in top 2): {hit_2:.4f}")
    assert hit_2 == 0.0, "Hit Rate@K should be 0.0 when no relevant items in top K"
    
    print("✓ PASSED")


def test_ndcg_at_k_perfect():
    """Test NDCG@K with perfect ranking (highest relevance first)."""
    print("\n" + "=" * 80)
    print("TEST: NDCG@K - Perfect Ranking")
    print("=" * 80)
    
    items = [
        Item(id="1", title="Item 1", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u1", status=ItemStatus.ACTIVE),
        Item(id="2", title="Item 2", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u2", status=ItemStatus.ACTIVE),
        Item(id="3", title="Item 3", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u3", status=ItemStatus.ACTIVE),
    ]
    
    from recommender import Recommendation
    recommendations = [
        Recommendation(item=items[0], similarity_score=0.9, rank=1),
        Recommendation(item=items[1], similarity_score=0.8, rank=2),
        Recommendation(item=items[2], similarity_score=0.7, rank=3),
    ]
    
    # Perfect ranking: 2, 1, 0
    relevance_labels = {"1": 2, "2": 1, "3": 0}
    
    evaluator = RecommendationEvaluator(None)
    
    ndcg_3 = evaluator.ndcg_at_k(recommendations, relevance_labels, 3)
    print(f"NDCG@3 (perfect ranking): {ndcg_3:.4f}")
    assert ndcg_3 == 1.0, "NDCG@K should be 1.0 for perfect ranking"
    
    print("✓ PASSED")


def test_ndcg_at_k_worst():
    """Test NDCG@K with worst ranking (lowest relevance first)."""
    print("\n" + "=" * 80)
    print("TEST: NDCG@K - Worst Ranking")
    print("=" * 80)
    
    items = [
        Item(id="1", title="Item 1", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u1", status=ItemStatus.ACTIVE),
        Item(id="2", title="Item 2", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u2", status=ItemStatus.ACTIVE),
        Item(id="3", title="Item 3", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u3", status=ItemStatus.ACTIVE),
    ]
    
    from recommender import Recommendation
    recommendations = [
        Recommendation(item=items[0], similarity_score=0.9, rank=1),
        Recommendation(item=items[1], similarity_score=0.8, rank=2),
        Recommendation(item=items[2], similarity_score=0.7, rank=3),
    ]
    
    # Worst ranking: 0, 1, 2 (reverse of ideal)
    relevance_labels = {"1": 0, "2": 1, "3": 2}
    
    evaluator = RecommendationEvaluator(None)
    
    ndcg_3 = evaluator.ndcg_at_k(recommendations, relevance_labels, 3)
    print(f"NDCG@3 (worst ranking): {ndcg_3:.4f}")
    assert ndcg_3 < 1.0, "NDCG@K should be less than 1.0 for imperfect ranking"
    assert ndcg_3 > 0.0, "NDCG@K should be greater than 0.0 when some relevance exists"
    
    print("✓ PASSED")


def test_ndcg_at_k_no_relevance():
    """Test NDCG@K when all items have zero relevance."""
    print("\n" + "=" * 80)
    print("TEST: NDCG@K - No Relevance")
    print("=" * 80)
    
    items = [
        Item(id="1", title="Item 1", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u1", status=ItemStatus.ACTIVE),
        Item(id="2", title="Item 2", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u2", status=ItemStatus.ACTIVE),
    ]
    
    from recommender import Recommendation
    recommendations = [
        Recommendation(item=items[0], similarity_score=0.9, rank=1),
        Recommendation(item=items[1], similarity_score=0.8, rank=2),
    ]
    
    # All zero relevance
    relevance_labels = {"1": 0, "2": 0}
    
    evaluator = RecommendationEvaluator(None)
    
    ndcg_2 = evaluator.ndcg_at_k(recommendations, relevance_labels, 2)
    print(f"NDCG@2 (all zero relevance): {ndcg_2:.4f}")
    # When all relevance is 0, DCG = 0, IDCG = 0, NDCG should be 0 (handled by division check)
    assert ndcg_2 == 0.0, "NDCG@K should be 0.0 when all relevance is 0"
    
    print("✓ PASSED")


def test_ndcg_at_k_empty_recommendations():
    """Test NDCG@K with empty recommendations."""
    print("\n" + "=" * 80)
    print("TEST: NDCG@K - Empty Recommendations")
    print("=" * 80)
    
    recommendations = []
    relevance_labels = {"1": 2, "2": 1}
    
    evaluator = RecommendationEvaluator(None)
    
    ndcg_5 = evaluator.ndcg_at_k(recommendations, relevance_labels, 5)
    print(f"NDCG@5 (empty recommendations): {ndcg_5:.4f}")
    assert ndcg_5 == 0.0, "NDCG@K should be 0.0 for empty recommendations"
    
    print("✓ PASSED")


def test_ndcg_at_k_fewer_than_k():
    """Test NDCG@K when fewer recommendations than K."""
    print("\n" + "=" * 80)
    print("TEST: NDCG@K - Fewer Than K Candidates")
    print("=" * 80)
    
    items = [
        Item(id="1", title="Item 1", description="Description", category="A", course="BSCS", year="1st year",
             condition="Good", owner_name="User", owner_id="u1", status=ItemStatus.ACTIVE),
    ]
    
    from recommender import Recommendation
    recommendations = [
        Recommendation(item=items[0], similarity_score=0.9, rank=1),
    ]
    
    relevance_labels = {"1": 2}
    
    evaluator = RecommendationEvaluator(None)
    
    ndcg_5 = evaluator.ndcg_at_k(recommendations, relevance_labels, 5)
    print(f"NDCG@5 (1 recommendation, K=5): {ndcg_5:.4f}")
    # Should be 1.0 since the single item is perfectly ranked
    assert ndcg_5 == 1.0, "NDCG@K should be 1.0 when all available items are perfectly ranked"
    
    print("✓ PASSED")


def run_all_tests():
    """Run all evaluation metric tests."""
    print("\n" + "=" * 80)
    print("EVALUATION METRICS TESTS")
    print("=" * 80)
    
    tests = [
        test_f1_at_k_perfect,
        test_f1_at_k_none_relevant,
        test_f1_at_k_partial,
        test_hit_rate_at_k_hit,
        test_hit_rate_at_k_miss,
        test_ndcg_at_k_perfect,
        test_ndcg_at_k_worst,
        test_ndcg_at_k_no_relevance,
        test_ndcg_at_k_empty_recommendations,
        test_ndcg_at_k_fewer_than_k,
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
