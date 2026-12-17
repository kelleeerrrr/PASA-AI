"""
Test seed selection with uniform category.
"""

import logging
import json
from gbfs_recommender import (
    GBFSRecommender, Item, ListingType, ItemStatus, SeedSelector, AttributeNormalizer, TextNormalizer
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
    
    # Test seed selection with target_category="uniforms"
    print("\n=== Testing seed selection with target_category='uniforms' ===")
    
    target_keywords = set()
    target_category = "uniforms"
    target_course = "bscs"
    target_year = "4th year"
    
    seeds = SeedSelector.select_personalized_seeds(
        items, target_keywords, target_category, target_course, target_year
    )
    
    print(f"\nSeeds selected: {len(seeds)}")
    for i, seed in enumerate(seeds):
        print(f"  [{i}] id='{seed.id}', title='{seed.title}', category='{seed.category}', course='{seed.course}'")
    
    # Count uniform seeds
    uniform_seeds = [s for s in seeds if 'uniform' in s.category.lower()]
    print(f"\nUniform seeds: {len(uniform_seeds)}/{len(seeds)}")


if __name__ == "__main__":
    main()
