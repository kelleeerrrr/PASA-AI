"""
Demo script for PASA AI Recommendation System.
Demonstrates the content-based filtering algorithm with actual PASA sample data.
"""

from ai_recommendation import ItemRecommender, load_sample_data, Item, ListingType


def print_separator(char="=", length=80):
    """Print a separator line."""
    print(char * length)


def print_recommendations(recommendations, execution_time):
    """Print recommendations in a formatted way."""
    print(f"\nExecution time: {execution_time:.4f} seconds")
    print(f"Found {len(recommendations)} recommendations:")
    print_separator()
    
    for rec in recommendations:
        print(f"\n#{rec.rank} - Similarity Score: {rec.similarity_score:.4f}")
        print(f"  Title: {rec.item.title}")
        print(f"  Description: {rec.item.description}")
        print(f"  Category: {rec.item.category}")
        print(f"  Course: {rec.item.course} | Year: {rec.item.year}")
        print(f"  Condition: {rec.item.condition} | Type: {rec.item.type.value}")
        print(f"  Price: ₱{rec.item.price:.2f} | Worth: ₱{rec.item.worth:.2f}")
        print(f"  Owner: {rec.item.owner_name}")


def demo_basic_recommendation():
    """Demo 1: Basic recommendation based on user interest."""
    print_separator()
    print("DEMO 1: Basic Recommendation - Architecture/Engineering Interest")
    print_separator()
    
    # Load sample data
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    # User interest: architecture/engineering related
    user_interest = "drafting tools engineering drawing instruments"
    
    print(f"\nUser Interest: '{user_interest}'")
    print(f"\nAvailable Items: {len(items)}")
    print("\nAll Marketplace Items:")
    for item in items:
        print(f"  - {item.title} ({item.category}) - {item.course} {item.year}")
    
    recommendations, exec_time = recommender.recommend(
        user_interest=user_interest,
        top_k=5
    )
    
    print_recommendations(recommendations, exec_time)


def demo_course_aware_recommendation():
    """Demo 2: Course-aware recommendation with profile matching."""
    print_separator()
    print("DEMO 2: Course-Aware Recommendation - BSCS 3rd Year Student")
    print_separator()
    
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    # User profile
    user_interest = "textbooks and reference materials for computer science"
    user_course = "BSCS"
    user_year = "3rd year"
    user_id = "u999"  # Not an owner of any items
    
    print(f"\nUser Profile:")
    print(f"  Interest: '{user_interest}'")
    print(f"  Course: {user_course}")
    print(f"  Year: {user_year}")
    
    recommendations, exec_time = recommender.recommend(
        user_interest=user_interest,
        user_course=user_course,
        user_year=user_year,
        user_id=user_id,
        top_k=5,
        course_boost=True
    )
    
    print_recommendations(recommendations, exec_time)


def demo_type_filtered_recommendation():
    """Demo 3: Recommendation filtered by listing type (free items)."""
    print_separator()
    print("DEMO 3: Type-Filtered Recommendation - Free Items Only")
    print_separator()
    
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    user_interest = "school supplies and materials"
    
    print(f"\nUser Interest: '{user_interest}'")
    print(f"Preferred Type: FREE")
    
    recommendations, exec_time = recommender.recommend(
        user_interest=user_interest,
        preferred_type=ListingType.FREE,
        top_k=5
    )
    
    print_recommendations(recommendations, exec_time)


def demo_similar_items():
    """Demo 4: Find items similar to a specific item."""
    print_separator()
    print("DEMO 4: Similar Items - Items Similar to 'Calculus Textbook'")
    print_separator()
    
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    reference_item_id = "item_004"  # Calculus textbook
    
    # Find the reference item
    reference_item = next((item for item in items if item.id == reference_item_id), None)
    if reference_item:
        print(f"\nReference Item:")
        print(f"  Title: {reference_item.title}")
        print(f"  Description: {reference_item.description}")
        print(f"  Category: {reference_item.category}")
    
    recommendations, exec_time = recommender.recommend_similar_to_item(
        reference_item_id=reference_item_id,
        top_k=5
    )
    
    print_recommendations(recommendations, exec_time)


def demo_exclude_own_items():
    """Demo 5: Exclude user's own items from recommendations."""
    print_separator()
    print("DEMO 5: Exclude Own Items - User 'u1' (Lloyd)")
    print_separator()
    
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    user_interest = "drafting and lab equipment"
    user_id = "u1"  # Lloyd owns items 001, 002, 003
    
    print(f"\nUser Interest: '{user_interest}'")
    print(f"User ID: {user_id}")
    print(f"\nItems owned by user {user_id}:")
    for item in items:
        if item.owner_id == user_id:
            print(f"  - {item.title}")
    
    recommendations, exec_time = recommender.recommend(
        user_interest=user_interest,
        user_id=user_id,
        top_k=5
    )
    
    print_recommendations(recommendations, exec_time)


def demo_statistics():
    """Demo 6: Show recommender statistics."""
    print_separator()
    print("DEMO 6: Recommender Statistics")
    print_separator()
    
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    stats = recommender.get_statistics()
    
    print(f"\nIndex Statistics:")
    print(f"  Total items in marketplace: {stats['total_items']}")
    print(f"  Active indexed items: {stats['indexed_items']}")
    print(f"  Vocabulary size (unique terms): {stats['vocabulary_size']}")
    print(f"  Average document length: {stats['avg_document_length']:.2f} words")


def main():
    """Run all demos."""
    print("\n" + "=" * 80)
    print("PASA AI RECOMMENDATION SYSTEM - DEMONSTRATION")
    print("Content-Based Filtering using TF-IDF and Cosine Similarity")
    print("=" * 80 + "\n")
    
    # Run all demos
    demo_basic_recommendation()
    print("\n\n")
    
    demo_course_aware_recommendation()
    print("\n\n")
    
    demo_type_filtered_recommendation()
    print("\n\n")
    
    demo_similar_items()
    print("\n\n")
    
    demo_exclude_own_items()
    print("\n\n")
    
    demo_statistics()
    
    print("\n" + "=" * 80)
    print("DEMONSTRATION COMPLETE")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
