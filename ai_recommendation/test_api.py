"""
API tests for PASA Recommendation FastAPI backend.
Tests the /recommend endpoint with various scenarios.
"""

from fastapi.testclient import TestClient
try:
    from ai_recommendation.api import app, MarketplaceItem, ListingTypeEnum, ItemStatusEnum
    from ai_recommendation.data_loader import Item, ListingType, ItemStatus
except ImportError:
    from api import app, MarketplaceItem, ListingTypeEnum, ItemStatusEnum
    from data_loader import Item, ListingType, ItemStatus


client = TestClient(app)


def create_sample_marketplace_items():
    """Create sample marketplace items for testing."""
    return [
        MarketplaceItem(
            id="item_001",
            title="Engineering drafting set",
            description="Complete set: T-square, triangles, compass, scale. Used for one semester.",
            category="Drafting tools",
            course="BSCS",
            year="1st year",
            condition="Like new",
            owner_name="Lloyd",
            owner_id="u1",
            type=ListingTypeEnum.FREE,
            price=0.0,
            worth=1200.0,
            status=ItemStatusEnum.ACTIVE
        ),
        MarketplaceItem(
            id="item_002",
            title="Calculus textbook (Stewart)",
            description="Few highlights in chapters 1 to 3. No torn pages.",
            category="Textbooks",
            course="BSIT",
            year="1st year",
            condition="Good",
            owner_name="Rjay",
            owner_id="u2",
            type=ListingTypeEnum.SELL,
            price=350.0,
            worth=900.0,
            status=ItemStatusEnum.ACTIVE
        ),
        MarketplaceItem(
            id="item_003",
            title="Data Structures book",
            description="Computer science data structures and algorithms textbook. Covers linked lists, trees, graphs.",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="New",
            owner_name="Rjay",
            owner_id="u2",
            type=ListingTypeEnum.SWAP,
            price=0.0,
            worth=1100.0,
            status=ItemStatusEnum.ACTIVE
        ),
    ]


def test_successful_recommendation():
    """Test successful recommendation request."""
    print("\n" + "=" * 80)
    print("TEST: Successful Recommendation Request")
    print("=" * 80)
    
    items = create_sample_marketplace_items()
    
    response = client.post(
        "/recommend",
        json={
            "user_interest": "drafting tools engineering drawing",
            "user_course": "BSCS",
            "user_year": "1st year",
            "top_k": 5,
            "marketplace_items": [item.model_dump() for item in items]
        }
    )
    
    print(f"Status Code: {response.status_code}")
    assert response.status_code == 200
    
    data = response.json()
    print(f"Number of recommendations: {len(data)}")
    assert len(data) > 0
    
    # Check response structure
    for rec in data:
        assert "item_id" in rec
        assert "rank" in rec
        assert "similarity_score" in rec
        assert "recommendation_type" in rec
        assert rec["recommendation_type"] in ["text_match", "fallback"]
    
    print("✓ PASSED")


def test_empty_marketplace():
    """Test recommendation with empty marketplace listings."""
    print("\n" + "=" * 80)
    print("TEST: Empty Marketplace Listings")
    print("=" * 80)
    
    response = client.post(
        "/recommend",
        json={
            "user_interest": "textbooks",
            "top_k": 5,
            "marketplace_items": []
        }
    )
    
    print(f"Status Code: {response.status_code}")
    # Should return 422 validation error due to min_length=1 on marketplace_items
    assert response.status_code == 422
    print("✓ PASSED - Validation error for empty marketplace")


def test_inactive_listing_exclusion():
    """Test that inactive listings are excluded from recommendations."""
    print("\n" + "=" * 80)
    print("TEST: Inactive Listing Exclusion")
    print("=" * 80)
    
    items = create_sample_marketplace_items()
    # Mark one item as sold
    items[0].status = ItemStatusEnum.SOLD
    
    response = client.post(
        "/recommend",
        json={
            "user_interest": "drafting tools",
            "top_k": 5,
            "marketplace_items": [item.model_dump() for item in items]
        }
    )
    
    print(f"Status Code: {response.status_code}")
    assert response.status_code == 200
    
    data = response.json()
    print(f"Number of recommendations: {len(data)}")
    
    # The sold item should not be in recommendations
    recommended_ids = [rec["item_id"] for rec in data]
    assert items[0].id not in recommended_ids
    print(f"Inactive item {items[0].id} excluded: True")
    print("✓ PASSED")


def test_own_item_exclusion():
    """Test that user's own items are excluded from recommendations."""
    print("\n" + "=" * 80)
    print("TEST: Own Item Exclusion")
    print("=" * 80)
    
    items = create_sample_marketplace_items()
    
    response = client.post(
        "/recommend",
        json={
            "user_id": "u1",
            "user_interest": "drafting tools",
            "top_k": 5,
            "marketplace_items": [item.model_dump() for item in items]
        }
    )
    
    print(f"Status Code: {response.status_code}")
    assert response.status_code == 200
    
    data = response.json()
    print(f"Number of recommendations: {len(data)}")
    
    # User u1's items should not be in recommendations
    recommended_ids = [rec["item_id"] for rec in data]
    u1_items = [item.id for item in items if item.owner_id == "u1"]
    
    for u1_item_id in u1_items:
        assert u1_item_id not in recommended_ids
    
    print(f"User u1's items excluded: True")
    print("✓ PASSED")


def test_preferred_listing_type():
    """Test filtering by preferred listing type."""
    print("\n" + "=" * 80)
    print("TEST: Preferred Listing Type")
    print("=" * 80)
    
    items = create_sample_marketplace_items()
    
    request_payload = {
        "user_interest": "item",
        "preferred_type": "free",
        "top_k": 5,
        "marketplace_items": [item.model_dump() for item in items]
    }
    
    print(f"Request payload: {request_payload}")
    
    response = client.post(
        "/recommend",
        json=request_payload
    )
    
    print(f"Status Code: {response.status_code}")
    
    if response.status_code != 200:
        print(f"Response body: {response.text}")
        print(f"Response JSON: {response.json()}")
    
    assert response.status_code == 200
    
    data = response.json()
    print(f"Number of recommendations: {len(data)}")
    
    # All recommendations should be FREE items
    for rec in data:
        item = next((item for item in items if item.id == rec["item_id"]), None)
        if item:
            assert item.type == ListingTypeEnum.FREE
    
    print("All recommendations are FREE items: True")
    print("✓ PASSED")


def test_zero_similarity_fallback():
    """Test general recommendation behavior when no text matches."""
    print("\n" + "=" * 80)
    print("TEST: Zero Similarity Fallback")
    print("=" * 80)
    
    items = create_sample_marketplace_items()
    
    response = client.post(
        "/recommend",
        json={
            "user_interest": "quantum physics nuclear fusion",
            "top_k": 5,
            "marketplace_items": [item.model_dump() for item in items]
        }
    )
    
    print(f"Status Code: {response.status_code}")
    assert response.status_code == 200
    
    data = response.json()
    print(f"Number of recommendations: {len(data)}")
    
    # General recommendations should be returned with small scores based on condition/course/year
    # Scores will be small but non-zero (e.g., 0.01 base + condition boost)
    assert len(data) > 0, "General recommendations should be returned with no text matches"
    
    for rec in data:
        # Scores will be small (general recommendations)
        assert rec["similarity_score"] >= 0.0
        assert rec["recommendation_type"] in ["text_match", "fallback"]
    
    print("General recommendations returned successfully")
    print("✓ PASSED")


def test_similar_items():
    """Test similar-items endpoint with category filtering."""
    print("\n" + "=" * 80)
    print("TEST: Similar Items")
    print("=" * 80)
    
    items = create_sample_marketplace_items()
    
    # Use the first item as reference (Engineering drafting set - Drafting tools category)
    reference_item = items[0]
    print(f"Reference item: {reference_item.title} (category: {reference_item.category}, id: {reference_item.id})")
    
    response = client.post(
        "/similar-items",
        json={
            "reference_item_id": reference_item.id,
            "top_k": 5,
            "marketplace_items": [item.model_dump() for item in items]
        }
    )
    
    print(f"Status Code: {response.status_code}")
    assert response.status_code == 200
    
    data = response.json()
    print(f"Number of similar items: {len(data)}")
    
    # Reference item should not be in results
    recommended_ids = [rec["item_id"] for rec in data]
    assert reference_item.id not in recommended_ids, "Reference item should not be in similar items"
    
    # All recommendations should be from the same category
    for rec in data:
        item = next((item for item in items if item.id == rec["item_id"]), None)
        if item:
            assert item.category.strip().lower() == reference_item.category.strip().lower(), \
                f"Item {item.id} category '{item.category}' does not match reference category '{reference_item.category}'"
    
    # All recommendations should have valid structure
    for rec in data:
        assert "item_id" in rec
        assert "rank" in rec
        assert "similarity_score" in rec
        assert "recommendation_type" in rec
        assert rec["similarity_score"] >= 0.0
    
    print("Similar items returned successfully")
    print(f"Similar item IDs: {recommended_ids}")
    print("✓ PASSED")


def test_similar_items_empty_category():
    """Test similar-items endpoint when no items share the category."""
    print("\n" + "=" * 80)
    print("TEST: Similar Items - Empty Category")
    print("=" * 80)
    
    items = create_sample_marketplace_items()
    
    # Create a unique category item using MarketplaceItem
    unique_item = MarketplaceItem(
        id="unique_001",
        title="Unique Item",
        description="This is the only item in this category",
        category="Unique Category",
        course="BSCS",
        year="1st year",
        condition="New",
        owner_name="Test User",
        owner_id="u4",
        type=ListingTypeEnum.SELL,
        status=ItemStatusEnum.ACTIVE
    )
    
    response = client.post(
        "/similar-items",
        json={
            "reference_item_id": unique_item.id,
            "top_k": 5,
            "marketplace_items": [unique_item.model_dump()] + [item.model_dump() for item in items]
        }
    )
    
    print(f"Status Code: {response.status_code}")
    assert response.status_code == 200
    
    data = response.json()
    print(f"Number of similar items: {len(data)}")
    
    # Should return empty list since no other items share the category
    assert len(data) == 0, "Should return empty list when no items share the category"
    
    print("Empty category handled correctly")
    print("✓ PASSED")


def test_invalid_request_data():
    """Test validation of invalid request data."""
    print("\n" + "=" * 80)
    print("TEST: Invalid Request Data")
    print("=" * 80)
    
    # Missing required field
    response = client.post(
        "/recommend",
        json={
            "user_interest": "",  # Empty string should fail min_length validation
            "top_k": 5,
            "marketplace_items": []
        }
    )
    
    print(f"Status Code (empty user_interest): {response.status_code}")
    assert response.status_code == 422
    
    # Invalid top_k value
    items = create_sample_marketplace_items()
    response = client.post(
        "/recommend",
        json={
            "user_interest": "textbooks",
            "top_k": 100,  # Exceeds max=50
            "marketplace_items": [item.model_dump() for item in items]
        }
    )
    
    print(f"Status Code (top_k > 50): {response.status_code}")
    assert response.status_code == 422
    
    print("✓ PASSED - Validation errors for invalid data")


def test_health_check():
    """Test health check endpoint."""
    print("\n" + "=" * 80)
    print("TEST: Health Check Endpoint")
    print("=" * 80)
    
    response = client.get("/health")
    
    print(f"Status Code: {response.status_code}")
    assert response.status_code == 200
    
    data = response.json()
    print(f"Response: {data}")
    assert data["status"] == "healthy"
    assert "service" in data
    
    print("✓ PASSED")


def test_root_endpoint():
    """Test root endpoint."""
    print("\n" + "=" * 80)
    print("TEST: Root Endpoint")
    print("=" * 80)
    
    response = client.get("/")
    
    print(f"Status Code: {response.status_code}")
    assert response.status_code == 200
    
    data = response.json()
    print(f"API Name: {data.get('name')}")
    print(f"Version: {data.get('version')}")
    assert "name" in data
    assert "endpoints" in data
    
    print("✓ PASSED")


def run_all_api_tests():
    """Run all API tests."""
    print("\n" + "=" * 80)
    print("PASA AI RECOMMENDATION API - TESTS")
    print("=" * 80)
    
    tests = [
        test_successful_recommendation,
        test_empty_marketplace,
        test_inactive_listing_exclusion,
        test_own_item_exclusion,
        test_preferred_listing_type,
        test_zero_similarity_fallback,
        test_similar_items,
        test_similar_items_empty_category,
        test_invalid_request_data,
        test_health_check,
        test_root_endpoint,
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
    print("API TEST SUMMARY")
    print("=" * 80)
    print(f"Passed: {passed}/{len(tests)}")
    print(f"Failed: {failed}/{len(tests)}")
    
    if failed == 0:
        print("\n✓ ALL API TESTS PASSED")
    else:
        print(f"\n✗ {failed} TEST(S) FAILED")
    
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_all_api_tests()
