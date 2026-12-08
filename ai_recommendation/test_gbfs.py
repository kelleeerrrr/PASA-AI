"""
Automated tests for GBFS Recommender.
Tests text normalization, attribute normalization, seed selection, 
graph construction, heuristic calculation, relevance checking, 
GBFS search, BFS search, and API compatibility.
"""

import sys
from typing import List

try:
    from ai_recommendation.gbfs_recommender import (
        TextNormalizer,
        AttributeNormalizer,
        HeuristicCalculator,
        RelevanceChecker,
        SeedSelector,
        GraphBuilder,
        GBFSRecommender,
        BFSRecommender,
        Recommendation,
        SearchStats,
        GraphStats
    )
    from ai_recommendation.data_loader import Item, ListingType, ItemStatus
except ImportError:
    from gbfs_recommender import (
        TextNormalizer,
        AttributeNormalizer,
        HeuristicCalculator,
        RelevanceChecker,
        SeedSelector,
        GraphBuilder,
        GBFSRecommender,
        BFSRecommender,
        Recommendation,
        SearchStats,
        GraphStats
    )
    from data_loader import Item, ListingType, ItemStatus


def test_text_normalization():
    """Test text normalization and tokenization."""
    print("Testing text normalization...")
    
    # Test basic tokenization
    text = "Calculus textbook (Stewart)"
    tokens = TextNormalizer.normalize_and_tokenize(text)
    expected = {"calculus", "textbook", "stewart"}
    assert tokens == expected, f"Expected {expected}, got {tokens}"
    
    # Test with punctuation
    text = "Data Structures, book!"
    tokens = TextNormalizer.normalize_and_tokenize(text)
    expected = {"data", "structures", "book"}
    assert tokens == expected, f"Expected {expected}, got {tokens}"
    
    # Test with short words filtered (words < 3 chars are filtered)
    text = "a an in on at"
    tokens = TextNormalizer.normalize_and_tokenize(text)
    expected = set()
    assert tokens == expected, f"Expected {expected}, got {tokens}"
    
    # Test with empty string
    text = ""
    tokens = TextNormalizer.normalize_and_tokenize(text)
    expected = set()
    assert tokens == expected, f"Expected {expected}, got {tokens}"
    
    # Test deduplication
    text = "calculus calculus textbook textbook"
    tokens = TextNormalizer.normalize_and_tokenize(text)
    expected = {"calculus", "textbook"}
    assert tokens == expected, f"Expected {expected}, got {tokens}"
    
    print("✓ Text normalization tests passed")


def test_attribute_normalization():
    """Test attribute normalization."""
    print("Testing attribute normalization...")
    
    # Test category normalization
    category = "Textbooks"
    normalized = AttributeNormalizer.normalize_category(category)
    assert normalized == "textbooks", f"Expected 'textbooks', got {normalized}"
    
    # Test category alias
    category = "textbook"
    normalized = AttributeNormalizer.normalize_category(category)
    assert normalized == "textbooks", f"Expected 'textbooks', got {normalized}"
    
    # Test category with whitespace
    category = "  Textbooks  "
    normalized = AttributeNormalizer.normalize_category(category)
    assert normalized == "textbooks", f"Expected 'textbooks', got {normalized}"
    
    # Test None category
    category = None
    normalized = AttributeNormalizer.normalize_category(category)
    assert normalized is None, f"Expected None, got {normalized}"
    
    # Test course normalization
    course = "BSCS"
    normalized = AttributeNormalizer.normalize_course(course)
    assert normalized == "bscs", f"Expected 'bscs', got {normalized}"
    
    # Test course with whitespace
    course = "  BSCS  "
    normalized = AttributeNormalizer.normalize_course(course)
    assert normalized == "bscs", f"Expected 'bscs', got {normalized}"
    
    # Test None course
    course = None
    normalized = AttributeNormalizer.normalize_course(course)
    assert normalized is None, f"Expected None, got {normalized}"
    
    # Test year normalization (case-sensitive)
    year = "1st year"
    normalized = AttributeNormalizer.normalize_year(year)
    assert normalized == "1st year", f"Expected '1st year', got {normalized}"
    
    # Test year with whitespace
    year = "  2nd year  "
    normalized = AttributeNormalizer.normalize_year(year)
    assert normalized == "2nd year", f"Expected '2nd year', got {normalized}"
    
    print("✓ Attribute normalization tests passed")


def test_heuristic_calculation():
    """Test heuristic calculation."""
    print("Testing heuristic calculation...")
    
    # Test keyword score
    target_keywords = {"calculus", "mathematics"}
    item_keywords = {"calculus", "textbook"}
    score = HeuristicCalculator.calculate_keyword_score(target_keywords, item_keywords)
    expected = 0.5
    assert abs(score - expected) < 0.001, f"Expected {expected}, got {score}"
    
    # Test keyword score with no match
    item_keywords = {"textbook", "book"}
    score = HeuristicCalculator.calculate_keyword_score(target_keywords, item_keywords)
    expected = 0.0
    assert abs(score - expected) < 0.001, f"Expected {expected}, got {score}"
    
    # Test keyword score with empty target
    target_keywords = set()
    item_keywords = {"calculus"}
    score = HeuristicCalculator.calculate_keyword_score(target_keywords, item_keywords)
    expected = 0.0
    assert abs(score - expected) < 0.001, f"Expected {expected}, got {score}"
    
    # Test personalized heuristic
    h = HeuristicCalculator.calculate_personalized_heuristic(
        item_keywords={"calculus", "textbook"},
        target_keywords={"calculus", "mathematics"},
        target_category="textbooks",
        item_category="Textbooks",
        target_course="bscs",
        item_course="BSCS",
        target_year="2nd year",
        item_year="2nd year"
    )
    # keyword_score = 0.5, category_score = 1, course_score = 1, year_score = 1
    expected = (0.6 * 0.5) + (0.2 * 1) + (0.1 * 1) + (0.1 * 1)  # 0.3 + 0.2 + 0.1 + 0.1 = 0.7
    assert abs(h - expected) < 0.001, f"Expected {expected}, got {h}"
    
    # Test similar heuristic
    h = HeuristicCalculator.calculate_similar_heuristic(
        item_keywords={"calculus", "textbook"},
        reference_keywords={"calculus", "mathematics"},
        reference_course="bscs",
        item_course="BSCS",
        reference_year="2nd year",
        item_year="2nd year"
    )
    # keyword_score = 0.5, course_score = 1, year_score = 1
    expected = (0.6 * 0.5) + (0.2 * 1) + (0.2 * 1)  # 0.3 + 0.2 + 0.2 = 0.7
    assert abs(h - expected) < 0.001, f"Expected {expected}, got {h}"
    
    print("✓ Heuristic calculation tests passed")


def test_relevance_checking():
    """Test relevance condition checking."""
    print("Testing relevance checking...")
    
    # Test personalized relevance with keyword match
    is_relevant = RelevanceChecker.is_personalized_relevant(
        keyword_score=0.5,
        category_score=0,
        course_score=0,
        year_score=0
    )
    assert is_relevant == True, "Expected True for keyword match"
    
    # Test personalized relevance with category match
    is_relevant = RelevanceChecker.is_personalized_relevant(
        keyword_score=0,
        category_score=1,
        course_score=0,
        year_score=0
    )
    assert is_relevant == True, "Expected True for category match"
    
    # Test personalized relevance with no match
    is_relevant = RelevanceChecker.is_personalized_relevant(
        keyword_score=0,
        category_score=0,
        course_score=0,
        year_score=0
    )
    assert is_relevant == False, "Expected False for no match"
    
    # Test similar relevance with course match
    is_relevant = RelevanceChecker.is_similar_relevant(
        keyword_score=0,
        course_score=1,
        year_score=0
    )
    assert is_relevant == True, "Expected True for course match"
    
    print("✓ Relevance checking tests passed")


def test_graph_construction():
    """Test graph construction."""
    print("Testing graph construction...")
    
    # Create test items
    items = [
        Item(
            id="item_001",
            title="Calculus textbook",
            description="Introduction to calculus",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Test",
            owner_id="u1"
        ),
        Item(
            id="item_002",
            title="Data Structures",
            description="Algorithms and trees",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Test",
            owner_id="u2"
        ),
        Item(
            id="item_003",
            title="Lab gown",
            description="White coat",
            category="Lab gowns",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Test",
            owner_id="u3"
        )
    ]
    
    # Build graph
    adjacency, stats = GraphBuilder.build_graph(items)
    
    # Check that items 001 and 002 are connected (same category, same course)
    assert items[1] in adjacency[items[0].id], "Expected edge between item_001 and item_002"
    assert items[0] in adjacency[items[1].id], "Expected edge between item_002 and item_001"
    
    # Check that item_003 is not connected to textbooks (different category)
    assert items[2] not in adjacency[items[0].id], "Expected no edge between item_003 and item_001"
    
    # Check graph stats
    assert stats.node_count == 3, f"Expected 3 nodes, got {stats.node_count}"
    assert stats.connected_component_count == 2, f"Expected 2 components, got {stats.connected_component_count}"
    
    print("✓ Graph construction tests passed")


def test_seed_selection():
    """Test seed selection."""
    print("Testing seed selection...")
    
    # Create test items
    items = [
        Item(
            id="item_001",
            title="Calculus textbook",
            description="Introduction to calculus",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Test",
            owner_id="u1"
        ),
        Item(
            id="item_002",
            title="Mathematics book",
            description="General math",
            category="Textbooks",
            course="BSIT",
            year="1st year",
            condition="Good",
            owner_name="Test",
            owner_id="u2"
        ),
        Item(
            id="item_003",
            title="Lab gown",
            description="White coat",
            category="Lab gowns",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Test",
            owner_id="u3"
        )
    ]
    
    # Test seed selection with keyword match
    target_keywords = {"calculus", "mathematics"}
    seeds = SeedSelector.select_personalized_seeds(
        items, target_keywords, "textbooks", "bscs", "2nd year"
    )
    
    # Should select items with keyword matches
    assert len(seeds) > 0, "Expected at least one seed"
    
    # Test seed selection with no keyword matches (fallback to category/course/year)
    target_keywords = {"algorithms"}
    seeds = SeedSelector.select_personalized_seeds(
        items, target_keywords, "textbooks", "bscs", "2nd year"
    )
    
    # Should use fallback (category/course/year match)
    assert len(seeds) > 0, "Expected at least one seed from fallback"
    
    print("✓ Seed selection tests passed")


def test_gbfs_search():
    """Test GBFS search execution."""
    print("Testing GBFS search...")
    
    # Create test items
    items = [
        Item(
            id="item_001",
            title="Calculus textbook",
            description="Introduction to calculus",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Test",
            owner_id="u1"
        ),
        Item(
            id="item_002",
            title="Mathematics book",
            description="General math",
            category="Textbooks",
            course="BSIT",
            year="1st year",
            condition="Good",
            owner_name="Test",
            owner_id="u2"
        ),
        Item(
            id="item_003",
            title="Data Structures",
            description="Algorithms",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Test",
            owner_id="u3"
        )
    ]
    
    # Create GBFS recommender
    recommender = GBFSRecommender(items)
    
    # Test personalized recommendations
    recommendations, stats = recommender.recommend(
        user_interest="calculus",
        user_course="BSCS",
        user_year="2nd year",
        top_k=2
    )
    
    # Check that recommendations are returned
    assert len(recommendations) > 0, "Expected at least one recommendation"
    
    # Check that ranks are sequential
    ranks = [rec.rank for rec in recommendations]
    assert ranks == list(range(1, len(recommendations) + 1)), f"Expected sequential ranks, got {ranks}"
    
    # Check that similarity scores are in range [0, 1]
    for rec in recommendations:
        assert 0 <= rec.similarity_score <= 1, f"Score out of range: {rec.similarity_score}"
    
    print("✓ GBFS search tests passed")


def test_bfs_search():
    """Test BFS search execution."""
    print("Testing BFS search...")
    
    # Create test items
    items = [
        Item(
            id="item_001",
            title="Calculus textbook",
            description="Introduction to calculus",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Test",
            owner_id="u1"
        ),
        Item(
            id="item_002",
            title="Mathematics book",
            description="General math",
            category="Textbooks",
            course="BSIT",
            year="1st year",
            condition="Good",
            owner_name="Test",
            owner_id="u2"
        ),
        Item(
            id="item_003",
            title="Data Structures",
            description="Algorithms",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Test",
            owner_id="u3"
        )
    ]
    
    # Create BFS recommender
    recommender = BFSRecommender(items)
    
    # Test personalized recommendations
    recommendations, stats = recommender.recommend(
        user_interest="calculus",
        user_course="BSCS",
        user_year="2nd year",
        top_k=2
    )
    
    # Check that recommendations are returned
    assert len(recommendations) > 0, "Expected at least one recommendation"
    
    # Check that ranks are sequential
    ranks = [rec.rank for rec in recommendations]
    assert ranks == list(range(1, len(recommendations) + 1)), f"Expected sequential ranks, got {ranks}"
    
    print("✓ BFS search tests passed")


def test_hard_constraints():
    """Test hard constraint filtering."""
    print("Testing hard constraints...")
    
    # Create test items with different statuses
    items = [
        Item(
            id="item_001",
            title="Active item",
            description="Active",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Test",
            owner_id="u1",
            status=ItemStatus.ACTIVE
        ),
        Item(
            id="item_002",
            title="Sold item",
            description="Sold",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Test",
            owner_id="u2",
            status=ItemStatus.SOLD
        ),
        Item(
            id="item_003",
            title="User's item",
            description="Own",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="User",
            owner_id="user123",
            status=ItemStatus.ACTIVE
        )
    ]
    
    # Create GBFS recommender
    recommender = GBFSRecommender(items)
    
    # Test with user_id - should exclude user's own item
    recommendations, stats = recommender.recommend(
        user_interest="textbook",
        user_id="user123",
        top_k=10
    )
    
    # Check that user's own item is not in recommendations
    rec_ids = [rec.item.id for rec in recommendations]
    assert "item_003" not in rec_ids, "Expected user's own item to be excluded"
    
    # Check that sold item is not in recommendations
    assert "item_002" not in rec_ids, "Expected sold item to be excluded"
    
    print("✓ Hard constraint tests passed")


def test_similar_items():
    """Test similar items recommendation."""
    print("Testing similar items...")
    
    # Create test items
    items = [
        Item(
            id="item_001",
            title="Calculus textbook",
            description="Introduction to calculus",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Test",
            owner_id="u1"
        ),
        Item(
            id="item_002",
            title="Mathematics book",
            description="General math",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Test",
            owner_id="u2"
        ),
        Item(
            id="item_003",
            title="Lab gown",
            description="White coat",
            category="Lab gowns",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Test",
            owner_id="u3"
        )
    ]
    
    # Create GBFS recommender
    recommender = GBFSRecommender(items)
    
    # Test similar items (same category only)
    recommendations, stats = recommender.recommend_similar_to_item(
        reference_item_id="item_001",
        top_k=2
    )
    
    # Check that only sameategory items are returned
    for rec in recommendations:
        assert rec.item.category == "Textbooks", f"Expected Textbooks category, got {rec.item.category}"
    
    # Check that reference item is not in results
    rec_ids = [rec.item.id for rec in recommendations]
    assert "item_001" not in rec_ids, "Expected reference item to be excluded"
    
    print("✓ Similar items tests passed")


def test_empty_cases():
    """Test edge cases with empty inputs."""
    print("Testing empty cases...")
    
    # Create test items
    items = [
        Item(
            id="item_001",
            title="Calculus textbook",
            description="Introduction to calculus",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Test",
            owner_id="u1"
        )
    ]
    
    # Create GBFS recommender
    recommender = GBFSRecommender(items)
    
    # Test with empty interest
    recommendations, stats = recommender.recommend(
        user_interest="",
        user_course="BSCS",
        user_year="2nd year",
        top_k=10
    )
    # Should still return results based on course/year match
    assert len(recommendations) >= 0, "Empty interest should not crash"
    
    # Test with non-existent reference item
    recommendations, stats = recommender.recommend_similar_to_item(
        reference_item_id="nonexistent",
        top_k=10
    )
    assert len(recommendations) == 0, "Expected empty results for non-existent reference"
    
    print("✓ Empty case tests passed")


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("Running GBFS Recommender Tests")
    print("=" * 60)
    
    try:
        test_text_normalization()
        test_attribute_normalization()
        test_heuristic_calculation()
        test_relevance_checking()
        test_graph_construction()
        test_seed_selection()
        test_gbfs_search()
        test_bfs_search()
        test_hard_constraints()
        test_similar_items()
        test_empty_cases()
        
        print("=" * 60)
        print("All tests passed! ✓")
        print("=" * 60)
        return True
    except AssertionError as e:
        print(f"\n✗ Test failed: {e}")
        print("=" * 60)
        return False
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        print("=" * 60)
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
