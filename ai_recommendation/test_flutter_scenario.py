"""
Test the exact Flutter scenario: BSCS user viewing 3 uniforms.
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


def main():
    items = load_sample_listings()
    print(f"Loaded {len(items)} items")
    
    # Find uniform items
    uniform_items = [item for item in items if 'uniform' in item.category.lower()]
    print(f"\nFound {len(uniform_items)} uniform items:")
    for item in uniform_items:
        print(f"  {item.id}: {item.title} - {item.category} - {item.course} - {item.year}")
    
    # Find BSCS uniform items
    bscs_uniforms = [item for item in uniform_items if item.course == 'BSCS']
    print(f"\nBSCS uniform items: {len(bscs_uniforms)}")
    for item in bscs_uniforms:
        print(f"  {item.id}: {item.title}")
    
    # Find BSIT uniform items
    bsit_uniforms = [item for item in uniform_items if item.course == 'BSIT']
    print(f"\nBSIT uniform items: {len(bsit_uniforms)}")
    for item in bsit_uniforms:
        print(f"  {item.id}: {item.title}")
    
    # Find "All courses" uniform items
    all_courses_uniforms = [item for item in uniform_items if item.course == 'All courses']
    print(f"\nAll courses uniform items: {len(all_courses_uniforms)}")
    for item in all_courses_uniforms:
        print(f"  {item.id}: {item.title}")
    
    # Test with BSCS user viewing 3 uniforms (matching Flutter scenario)
    if len(uniform_items) >= 3:
        viewed_uniform = [
            {"title": uniform_items[0].title, "description": uniform_items[0].description, "category": uniform_items[0].category, "course": uniform_items[0].course, "year": uniform_items[0].year},
            {"title": uniform_items[1].title, "description": uniform_items[1].description, "category": uniform_items[1].category, "course": uniform_items[1].course, "year": uniform_items[1].year},
            {"title": uniform_items[2].title, "description": uniform_items[2].description, "category": uniform_items[2].category, "course": uniform_items[2].course, "year": uniform_items[2].year},
        ]
        
        print("\n=== Testing with BSCS user viewing 3 uniforms ===")
        print(f"Viewed items:")
        for i, rec in enumerate(viewed_uniform):
            print(f"  [{i}] title='{rec['title']}', category='{rec['category']}', course='{rec['course']}'")
        
        # Use BSIT uniform items to match the viewed items
        bsit_uniforms = [item for item in uniform_items if item.course == 'BSIT']
        if len(bsit_uniforms) >= 3:
            viewed_uniform = [
                {"title": bsit_uniforms[0].title, "description": bsit_uniforms[0].description, "category": bsit_uniforms[0].category, "course": bsit_uniforms[0].course, "year": bsit_uniforms[0].year},
                {"title": bsit_uniforms[1].title, "description": bsit_uniforms[1].description, "category": bsit_uniforms[1].category, "course": bsit_uniforms[1].course, "year": bsit_uniforms[1].year},
                {"title": bsit_uniforms[2].title, "description": bsit_uniforms[2].description, "category": bsit_uniforms[2].category, "course": bsit_uniforms[2].course, "year": bsit_uniforms[2].year},
            ]
            print(f"\nUsing BSIT uniform items (matching viewed items):")
            for i, rec in enumerate(viewed_uniform):
                print(f"  [{i}] title='{rec['title']}', category='{rec['category']}', course='{rec['course']}'")
        
        recommender = GBFSRecommender(items)
        recommendations, stats = recommender.recommend(
            user_interest="",
            search_history=None,
            viewed_items=None,
            saved_items=None,
            viewed_items_structured=viewed_uniform,
            user_course="BSCS",  # Match Flutter scenario
            user_year="4th year",  # Match Flutter scenario
            user_id="user1",
            top_k=5  # Match Flutter scenario
        )
        
        print(f"\nRecommendations ({len(recommendations)}):")
        uniform_count = 0
        for i, rec in enumerate(recommendations):
            is_uniform = 'uniform' in rec.item.category.lower()
            if is_uniform:
                uniform_count += 1
            marker = "✓" if is_uniform else " "
            print(f"  [{i}] {marker} {rec.item.id}: {rec.item.title} - {rec.item.category} - {rec.item.course} - score={rec.similarity_score:.4f}")
        
        print(f"\nUniform items in recommendations: {uniform_count}/{len(recommendations)}")
        
        # Also test with BSIT user for comparison
        print("\n=== Testing with BSIT user viewing 3 uniforms (for comparison) ===")
        recommender2 = GBFSRecommender(items)
        recommendations2, stats2 = recommender2.recommend(
            user_interest="",
            search_history=None,
            viewed_items=None,
            saved_items=None,
            viewed_items_structured=viewed_uniform,
            user_course="BSIT",
            user_year="4th year",
            user_id="user1",
            top_k=5
        )
        
        print(f"\nRecommendations ({len(recommendations2)}):")
        uniform_count2 = 0
        for i, rec in enumerate(recommendations2):
            is_uniform = 'uniform' in rec.item.category.lower()
            if is_uniform:
                uniform_count2 += 1
            marker = "✓" if is_uniform else " "
            print(f"  [{i}] {marker} {rec.item.id}: {rec.item.title} - {rec.item.category} - {rec.item.course} - score={rec.similarity_score:.4f}")
        
        print(f"\nUniform items in recommendations: {uniform_count2}/{len(recommendations2)}")


if __name__ == "__main__":
    main()
