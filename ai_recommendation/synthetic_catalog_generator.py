"""
Synthetic Catalog Generator for Larger-Scale Evaluation

Generates realistic PASA marketplace listings at scale (100, 500, 1000 items).
Uses realistic categories, courses, years, and item types.
"""

import random
from typing import List
from dataclasses import dataclass

try:
    from ai_recommendation.data_loader import Item, ListingType, ItemStatus
except ImportError:
    from data_loader import Item, ListingType, ItemStatus


# Realistic PASA categories
CATEGORIES = [
    "Textbooks",
    "Calculators",
    "Drafting tools",
    "Lab gowns",
    "Uniforms",
    "School supplies",
]

# Realistic courses
COURSES = [
    "BSCS",
    "BSIT",
    "BSCE",
    "BSEE",
    "BSME",
    "BSA",
    "BSBA",
    "all courses",
]

# Realistic years
YEARS = [
    "1st year",
    "2nd year",
    "3rd year",
    "4th year",
]

# Realistic conditions
CONDITIONS = [
    "Brand new",
    "Like new",
    "Good",
    "Fair",
]

# Listing types
TYPES = [ListingType.SELL, ListingType.SWAP, ListingType.FREE]

# Sample titles and descriptions by category
CATEGORY_TEMPLATES = {
    "Textbooks": [
        ("{course} {subject} textbook", "Standard textbook for {course} {subject} course. {condition} condition."),
        ("{subject} for {course}", "Complete {subject} materials for {course} students. {condition}."),
        ("{course} reference book", "Reference book for {course} subjects. {condition}."),
    ],
    "Calculators": [
        ("Scientific calculator", "Scientific calculator for engineering and math courses. {condition}."),
        ("Graphing calculator", "Graphing calculator for advanced mathematics. {condition}."),
        ("Basic calculator", "Basic calculator for general use. {condition}."),
    ],
    "Drafting tools": [
        ("Drafting set", "Complete drafting set for engineering students. {condition}."),
        ("T-square", "T-square for technical drawing. {condition}."),
        ("Drafting compass", "Drafting compass for precision drawing. {condition}."),
    ],
    "Lab gowns": [
        ("Laboratory gown", "Standard laboratory gown for science courses. {condition}."),
        ("Lab coat", "Lab coat for laboratory work. {condition}."),
    ],
    "Uniforms": [
        ("PE uniform", "Physical education uniform. {condition}."),
        ("School uniform", "Standard school uniform. {condition}."),
    ],
    "School supplies": [
        ("Notebooks set", "Set of notebooks for school use. {condition}."),
        ("Pens and pencils", "Assortment of pens and pencils. {condition}."),
        ("Backpack", "School backpack for carrying books. {condition}."),
    ],
}

# Subject keywords for textbooks
SUBJECTS = [
    "Calculus",
    "Physics",
    "Chemistry",
    "Programming",
    "Data Structures",
    "Algorithms",
    "Circuits",
    "Mechanics",
    "Accounting",
    "Economics",
]


def generate_synthetic_catalog(size: int, random_seed: int = 42) -> List[Item]:
    """
    Generate a synthetic PASA marketplace catalog.
    
    Args:
        size: Number of items to generate (100, 500, or 1000)
        random_seed: Random seed for reproducibility
        
    Returns:
        List of Item objects
    """
    random.seed(random_seed)
    
    items = []
    
    for i in range(size):
        # Randomly select attributes
        category = random.choice(CATEGORIES)
        course = random.choice(COURSES)
        year = random.choice(YEARS)
        condition = random.choice(CONDITIONS)
        listing_type = random.choice(TYPES)
        item_status = ItemStatus.ACTIVE
        
        # Generate title and description
        templates = CATEGORY_TEMPLATES[category]
        title_template, desc_template = random.choice(templates)
        
        # Fill in template placeholders
        subject = random.choice(SUBJECTS) if category == "Textbooks" else ""
        
        title = title_template.format(
            course=course,
            subject=subject,
        )
        
        description = desc_template.format(
            course=course,
            subject=subject,
            condition=condition,
        )
        
        # Generate price and worth
        price = round(random.uniform(50, 500), 2)
        worth = round(price * random.uniform(1.5, 3.0), 2)
        
        # Generate owner
        owner_id = f"user_{random.randint(1, 100)}"
        owner_name = f"Student {random.randint(1, 100)}"
        
        # Generate swap_for if type is SWAP
        swap_for = None
        if listing_type == ListingType.SWAP:
            swap_for = random.choice(CATEGORIES)
        
        # Create item
        item = Item(
            id=f"synth_{i:04d}",
            title=title,
            description=description,
            category=category,
            course=course,
            year=year,
            condition=condition,
            owner_name=owner_name,
            owner_id=owner_id,
            type=listing_type,
            price=price,
            worth=worth,
            swap_for=swap_for,
            mine=False,
            status=item_status,
        )
        
        items.append(item)
    
    return items


def generate_synthetic_relevance_judgments(
    items: List[Item],
    queries: List[str],
    random_seed: int = 42
) -> dict:
    """
    Generate synthetic relevance judgments for evaluation.
    
    NOTE: These are SYNTHETIC judgments based on keyword matching.
    They are NOT from real user behavior and should be clearly labeled as synthetic.
    
    Args:
        items: List of Item objects
        queries: List of query strings
        random_seed: Random seed for reproducibility
        
    Returns:
        Dictionary mapping queries to relevance judgments (item_id -> score 0,1,2)
    """
    random.seed(random_seed)
    
    try:
        from ai_recommendation.gbfs_recommender import TextNormalizer
    except ImportError:
        from gbfs_recommender import TextNormalizer
    
    judgments = {}
    
    for query in queries:
        query_keywords = TextNormalizer.normalize_and_tokenize(query)
        
        query_judgments = {}
        for item in items:
            item_keywords = TextNormalizer.normalize_and_tokenize(item.get_combined_text())
            
            # Calculate keyword overlap (Jaccard-like)
            if not query_keywords or not item_keywords:
                relevance = 0
            else:
                overlap = len(query_keywords & item_keywords)
                union = len(query_keywords | item_keywords)
                score = overlap / union if union > 0 else 0
                
                # Map score to relevance (0, 1, 2)
                if score >= 0.5:
                    relevance = 2  # Highly relevant
                elif score >= 0.2:
                    relevance = 1  # Partially relevant
                else:
                    relevance = 0  # Not relevant
            
            query_judgments[item.id] = relevance
        
        judgments[query] = query_judgments
    
    return judgments


def main():
    """Generate synthetic catalogs of different sizes."""
    print("\n" + "=" * 80)
    print("SYNTHETIC CATALOG GENERATOR")
    print("=" * 80)
    
    sizes = [100, 500, 1000]
    
    for size in sizes:
        print(f"\nGenerating {size} items...")
        items = generate_synthetic_catalog(size, random_seed=42)
        
        # Print statistics
        category_counts = {}
        for item in items:
            category_counts[item.category] = category_counts.get(item.category, 0) + 1
        
        print(f"  Generated {len(items)} items")
        print(f"  Category distribution:")
        for category, count in sorted(category_counts.items()):
            print(f"    {category}: {count}")
        
        # Save to file
        filename = f"synthetic_catalog_{size}.py"
        with open(filename, 'w') as f:
            f.write(f"# Synthetic catalog with {size} items\n")
            f.write(f"# Generated with random seed 42\n\n")
            f.write("from typing import List\n")
            f.write("try:\n")
            f.write("    from ai_recommendation.data_loader import Item, ListingType, ItemStatus\n")
            f.write("except ImportError:\n")
            f.write("    from data_loader import Item, ListingType, ItemStatus\n\n")
            f.write("def load_synthetic_catalog_" + str(size) + "() -> List[Item]:\n")
            f.write('    """Load synthetic catalog with ' + str(size) + ' items."""\n')
            f.write("    return [\n")
            for item in items:
                f.write(f"        Item(\n")
                f.write(f'            id="{item.id}",\n')
                f.write(f'            title="{item.title}",\n')
                f.write(f'            description="{item.description}",\n')
                f.write(f'            category="{item.category}",\n')
                f.write(f'            course="{item.course}",\n')
                f.write(f'            year="{item.year}",\n')
                f.write(f'            condition="{item.condition}",\n')
                f.write(f'            owner_name="{item.owner_name}",\n')
                f.write(f'            owner_id="{item.owner_id}",\n')
                f.write(f'            type=ListingType.{item.type.name},\n')
                f.write(f'            price={item.price},\n')
                f.write(f'            worth={item.worth},\n')
                f.write(f'            swap_for={repr(item.swap_for)},\n')
                f.write(f'            mine={item.mine},\n')
                f.write(f'            status=ItemStatus.{item.status.name},\n')
                f.write(f"        ),\n")
            f.write("    ]\n")
        
        print(f"  Saved to {filename}")
    
    print("\n" + "=" * 80)
    print("GENERATION COMPLETE")
    print("=" * 80)
    print("\nNOTE: These are SYNTHETIC catalogs for evaluation purposes.")
    print("They do not represent real marketplace data.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
