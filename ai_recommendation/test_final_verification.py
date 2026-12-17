"""
Final verification of PASA personalized recommendation system.

Tests 6 controlled scenarios to verify:
- Saved items (weight 2.0) influence recommendations
- Viewed listings (weight 1.0) influence recommendations
- Search history (weight 1.0) influences recommendations
- Recency weighting for viewed items
- GBFS algorithm integrity
"""

import logging
import json
from gbfs_recommender import (
    GBFSRecommender, Item, ListingType, ItemStatus
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s'
)

def load_sample_listings():
    """Load sample listings from the JSON file."""
    try:
        with open('assets/sample_listings.json', 'r') as f:
            data = json.load(f)
        
        items = []
        for item_data in data:
            item = Item(
                id=item_data['id'],
                title=item_data['title'],
                description=item_data['description'],
                category=item_data['category'],
                course=item_data['course'],
                year=item_data['year'],
                condition=item_data['condition'],
                owner_name=item_data['owner_name'],
                owner_id=item_data['owner_id'],
                type=ListingType(item_data['type']),
                price=item_data['price'],
                worth=item_data['worth'],
                swap_for=item_data.get('swap_for'),
                mine=item_data['mine'],
                status=ItemStatus(item_data['status'])
            )
            items.append(item)
        
        return items
    except Exception as e:
        print(f"Error loading sample listings: {e}")
        return []


def run_scenario(name, saved_items=None, viewed_items=None, search_history=None, user_interest=""):
    """Run a recommendation scenario and report results."""
    print(f"\n{'='*80}")
    print(f"SCENARIO: {name}")
    print(f"{'='*80}")
    
    items = load_sample_listings()
    recommender = GBFSRecommender(items)
    
    # Build structured viewed items
    viewed_structured = None
    if viewed_items:
        viewed_structured = viewed_items
    
    # Build structured search history
    search_structured = None
    if search_history:
        search_structured = [{"query": q} for q in search_history]
    
    print(f"\nInteraction signals:")
    print(f"  Saved items: {len(saved_items) if saved_items else 0}")
    if saved_items:
        for i, item in enumerate(saved_items):
            print(f"    [{i}] title='{item['title']}', category='{item['category']}'")
    print(f"  Viewed items: {len(viewed_items) if viewed_items else 0}")
    if viewed_items:
        for i, item in enumerate(viewed_items):
            print(f"    [{i}] title='{item['title']}', category='{item['category']}'")
    print(f"  Search history: {len(search_history) if search_history else 0}")
    if search_history:
        for i, query in enumerate(search_history):
            print(f"    [{i}] query='{query}'")
    print(f"  User interest: '{user_interest}'")
    
    recommendations, stats = recommender.recommend(
        user_interest=user_interest,
        search_history=None,
        viewed_items=None,
        saved_items=saved_items,
        search_history_structured=search_structured,
        viewed_items_structured=viewed_structured,
        user_course="BSCS",
        user_year="3rd year",
        user_id="user1",
        top_k=5
    )
    
    print(f"\nFinal top-5 recommendations:")
    for i, rec in enumerate(recommendations):
        print(f"  [{i}] id={rec.item.id}, category='{rec.item.category}', score={rec.similarity_score:.4f}")
    
    categories = set(rec.item.category for rec in recommendations)
    print(f"\nCategories: {categories}")
    
    return recommendations, categories


def main():
    print("="*80)
    print("FINAL VERIFICATION: PERSONALIZED RECOMMENDATION SYSTEM")
    print("="*80)
    
    # Scenario A: No interactions
    recs_a, cats_a = run_scenario(
        "A: No saved items, viewed listings, or search history",
        saved_items=None,
        viewed_items=None,
        search_history=None,
        user_interest=""
    )
    
    # Scenario B: User saves a textbook
    recs_b, cats_b = run_scenario(
        "B: User saves a textbook",
        saved_items=[
            {"title": "Calculus Textbook", "description": "Mathematics textbook for calculus", "category": "Textbooks", "course": "BSCS", "year": "3rd year"}
        ],
        viewed_items=None,
        search_history=None,
        user_interest=""
    )
    
    # Scenario C: User views a uniform listing
    recs_c, cats_c = run_scenario(
        "C: User views a uniform listing",
        saved_items=None,
        viewed_items=[
            {"title": "Security Guard Uniform", "description": "Security guard uniform for work", "category": "Uniforms", "course": "All courses", "year": "All years"}
        ],
        search_history=None,
        user_interest=""
    )
    
    # Scenario D: User searches for calculators
    recs_d, cats_d = run_scenario(
        "D: User searches for calculators",
        saved_items=None,
        viewed_items=None,
        search_history=["scientific calculator", "engineering calculator"],
        user_interest=""
    )
    
    # Scenario E: User saves a textbook, views a uniform, and searches for calculators
    recs_e, cats_e = run_scenario(
        "E: Save textbook + view uniform + search calculators",
        saved_items=[
            {"title": "Calculus Textbook", "description": "Mathematics textbook for calculus", "category": "Textbooks", "course": "BSCS", "year": "3rd year"}
        ],
        viewed_items=[
            {"title": "Security Guard Uniform", "description": "Security guard uniform for work", "category": "Uniforms", "course": "All courses", "year": "All years"}
        ],
        search_history=["scientific calculator"],
        user_interest=""
    )
    
    # Scenario F: User views two listings in different chronological orders
    print(f"\n{'='*80}")
    print(f"SCENARIO F: RECENCY WEIGHTING VERIFICATION")
    print(f"{'='*80}")
    
    print(f"\nF1: View textbook first, then uniform (textbook is older)")
    recs_f1, cats_f1 = run_scenario(
        "F1: Textbook viewed (older), Uniform viewed (newer)",
        saved_items=None,
        viewed_items=[
            {"title": "Calculus Textbook", "description": "Mathematics textbook", "category": "Textbooks", "course": "BSCS", "year": "3rd year"},
            {"title": "Security Guard Uniform", "description": "Security uniform", "category": "Uniforms", "course": "All courses", "year": "All years"}
        ],
        search_history=None,
        user_interest=""
    )
    
    print(f"\nF2: View uniform first, then textbook (uniform is older)")
    recs_f2, cats_f2 = run_scenario(
        "F2: Uniform viewed (older), Textbook viewed (newer)",
        saved_items=None,
        viewed_items=[
            {"title": "Security Guard Uniform", "description": "Security uniform", "category": "Uniforms", "course": "All courses", "year": "All years"},
            {"title": "Calculus Textbook", "description": "Mathematics textbook", "category": "Textbooks", "course": "BSCS", "year": "3rd year"}
        ],
        search_history=None,
        user_interest=""
    )
    
    # Summary
    print(f"\n{'='*80}")
    print(f"SCENARIO SUMMARY")
    print(f"{'='*80}")
    print(f"A (No interactions): {len(cats_a)} categories - {cats_a}")
    print(f"B (Save textbook): {len(cats_b)} categories - {cats_b}")
    print(f"C (View uniform): {len(cats_c)} categories - {cats_c}")
    print(f"D (Search calculators): {len(cats_d)} categories - {cats_d}")
    print(f"E (Save + view + search): {len(cats_e)} categories - {cats_e}")
    print(f"F1 (Textbook older, Uniform newer): {len(cats_f1)} categories - {cats_f1}")
    print(f"F2 (Uniform older, Textbook newer): {len(cats_f2)} categories - {cats_f2}")
    
    # Compare F1 and F2 for recency effect
    ids_f1 = [rec.item.id for rec in recs_f1]
    ids_f2 = [rec.item.id for rec in recs_f2]
    print(f"\nRecency effect: Recommendations changed = {ids_f1 != ids_f2}")
    
    print(f"\n{'='*80}")
    print(f"VERIFICATION COMPLETE")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
