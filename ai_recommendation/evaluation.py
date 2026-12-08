"""
Evaluation metrics for the PASA AI Recommendation System.
Includes precision@K, recall@K, coverage, and similarity score analysis.
"""

import time
from typing import List, Dict, Set
from collections import defaultdict

from ai_recommendation.recommender import ItemRecommender, Recommendation
from ai_recommendation.data_loader import Item, load_sample_data


class RecommendationEvaluator:
    """
    Evaluates recommendation system performance.
    
    Note: In a real-world scenario, we would need ground-truth relevance labels
    from user interactions (clicks, saves, purchases). For this prototype,
    we use controlled demonstrations and analyze similarity scores.
    """

    def __init__(self, recommender: ItemRecommender):
        """
        Initialize evaluator with a recommender.
        
        Args:
            recommender: The ItemRecommender to evaluate
        """
        self.recommender = recommender

    def precision_at_k(self, recommendations: List[Recommendation], relevant_items: Set[str], k: int) -> float:
        """
        Calculate Precision@K.
        
        Precision@K = (Number of relevant items in top K) / K
        
        Args:
            recommendations: List of ranked recommendations
            relevant_items: Set of item IDs that are considered relevant
            k: The cutoff rank
            
        Returns:
            Precision@K score (0.0 to 1.0)
        """
        if k <= 0 or not recommendations:
            return 0.0
        
        top_k = recommendations[:k]
        relevant_count = sum(1 for rec in top_k if rec.item.id in relevant_items)
        
        return relevant_count / k

    def recall_at_k(self, recommendations: List[Recommendation], relevant_items: Set[str], k: int) -> float:
        """
        Calculate Recall@K.
        
        Recall@K = (Number of relevant items in top K) / (Total relevant items)
        
        Args:
            recommendations: List of ranked recommendations
            relevant_items: Set of item IDs that are considered relevant
            k: The cutoff rank
            
        Returns:
            Recall@K score (0.0 to 1.0)
        """
        if not relevant_items:
            return 0.0
        
        top_k = recommendations[:k]
        relevant_count = sum(1 for rec in top_k if rec.item.id in relevant_items)
        
        return relevant_count / len(relevant_items)

    def coverage(self, all_items: List[Item], recommendation_sets: List[List[Recommendation]]) -> float:
        """
        Calculate catalog coverage.
        
        Coverage = (Number of distinct items recommended) / (Total items in catalog)
        
        Note: Only counts items with positive similarity scores. Fallback items
        with 0.0 similarity are not counted in coverage.
        
        Args:
            all_items: All items in the marketplace
            recommendation_sets: List of recommendation lists for different queries
            
        Returns:
            Coverage score (0.0 to 1.0)
        """
        if not all_items:
            return 0.0
        
        recommended_ids = set()
        for rec_list in recommendation_sets:
            for rec in rec_list:
                # Only count items with positive similarity (not fallback items)
                if rec.similarity_score > 0:
                    recommended_ids.add(rec.item.id)
        
        return len(recommended_ids) / len(all_items)

    def average_similarity_score(self, recommendations: List[Recommendation]) -> Dict[str, float]:
        """
        Calculate average similarity score statistics.
        
        Args:
            recommendations: List of recommendations
            
        Returns:
            Dictionary with mean, min, max similarity scores
        """
        if not recommendations:
            return {'mean': 0.0, 'min': 0.0, 'max': 0.0}
        
        scores = [rec.similarity_score for rec in recommendations]
        
        return {
            'mean': sum(scores) / len(scores),
            'min': min(scores),
            'max': max(scores)
        }

    def evaluate_query(
        self,
        user_interest: str,
        relevant_categories: Set[str],
        k_values: List[int] = [5, 10]
    ) -> Dict:
        """
        Evaluate a single query against the recommender.
        
        For this prototype, we define "relevant" items as those whose category
        matches the user's interest categories. This is a simplified relevance
        definition for demonstration purposes.
        
        Args:
            user_interest: The query text
            relevant_categories: Set of categories considered relevant for this query
            k_values: List of K values for precision/recall calculation
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Get recommendations
        recommendations, exec_time = self.recommender.recommend(
            user_interest=user_interest,
            top_k=10
        )
        
        # Define relevant items based on category matching
        relevant_items = {
            item.id for item in self.recommender._active_items
            if item.category in relevant_categories
        }
        
        # Calculate metrics
        results = {
            'query': user_interest,
            'execution_time': exec_time,
            'num_recommendations': len(recommendations),
            'num_relevant_items': len(relevant_items),
            'similarity_stats': self.average_similarity_score(recommendations)
        }
        
        # Calculate precision@K and recall@K for each K
        for k in k_values:
            results[f'precision@{k}'] = self.precision_at_k(recommendations, relevant_items, k)
            results[f'recall@{k}'] = self.recall_at_k(recommendations, relevant_items, k)
        
        return results

    def run_controlled_evaluation(self) -> Dict:
        """
        Run a controlled evaluation with predefined test cases.
        
        Returns:
            Dictionary with overall evaluation results
        """
        print("\n" + "=" * 80)
        print("CONTROLLED EVALUATION")
        print("=" * 80)
        
        # Define test cases with expected relevant categories
        test_cases = [
            {
                'query': 'drafting tools engineering drawing',
                'relevant_categories': {'Drafting tools'}
            },
            {
                'query': 'textbooks calculus mathematics',
                'relevant_categories': {'Textbooks'}
            },
            {
                'query': 'calculators scientific calculator',
                'relevant_categories': {'Calculators'}
            },
            {
                'query': 'lab gowns laboratory equipment',
                'relevant_categories': {'Lab gowns'}
            },
            {
                'query': 'uniforms PE uniform',
                'relevant_categories': {'Uniforms'}
            }
        ]
        
        results = []
        recommendation_sets = []
        
        for test_case in test_cases:
            print(f"\nEvaluating query: '{test_case['query']}'")
            print(f"Relevant categories: {test_case['relevant_categories']}")
            
            result = self.evaluate_query(
                user_interest=test_case['query'],
                relevant_categories=test_case['relevant_categories'],
                k_values=[5, 10]
            )
            
            results.append(result)
            
            # Collect recommendations for coverage calculation
            recommendations, _ = self.recommender.recommend(
                user_interest=test_case['query'],
                top_k=10
            )
            recommendation_sets.append(recommendations)
            
            print(f"  Execution time: {result['execution_time']:.4f}s")
            print(f"  Precision@5: {result['precision@5']:.4f}")
            print(f"  Recall@5: {result['recall@5']:.4f}")
            print(f"  Precision@10: {result['precision@10']:.4f}")
            print(f"  Recall@10: {result['recall@10']:.4f}")
            print(f"  Avg similarity: {result['similarity_stats']['mean']:.4f}")
        
        # Calculate overall coverage
        all_items = self.recommender._active_items
        coverage = self.coverage(all_items, recommendation_sets)
        
        print(f"\nCoverage calculation details:")
        print(f"  Total active items in catalog: {len(all_items)}")
        print(f"  Distinct items recommended (similarity > 0): {len(set().union(*[set([rec.item.id for rec in recs if rec.similarity_score > 0]) for recs in recommendation_sets]))}")
        print(f"  Coverage: {coverage:.4f}")
        
        # Calculate average metrics across all test cases
        avg_precision_5 = sum(r['precision@5'] for r in results) / len(results)
        avg_recall_5 = sum(r['recall@5'] for r in results) / len(results)
        avg_precision_10 = sum(r['precision@10'] for r in results) / len(results)
        avg_recall_10 = sum(r['recall@10'] for r in results) / len(results)
        avg_exec_time = sum(r['execution_time'] for r in results) / len(results)
        
        print("\n" + "=" * 80)
        print("OVERALL RESULTS")
        print("=" * 80)
        print(f"Catalog Coverage: {coverage:.4f} ({coverage * 100:.2f}%)")
        print(f"Average Precision@5: {avg_precision_5:.4f}")
        print(f"Average Recall@5: {avg_recall_5:.4f}")
        print(f"Average Precision@10: {avg_precision_10:.4f}")
        print(f"Average Recall@10: {avg_recall_10:.4f}")
        print(f"Average Execution Time: {avg_exec_time:.4f}s")
        
        return {
            'coverage': coverage,
            'avg_precision_5': avg_precision_5,
            'avg_recall_5': avg_recall_5,
            'avg_precision_10': avg_precision_10,
            'avg_recall_10': avg_recall_10,
            'avg_execution_time': avg_exec_time,
            'detailed_results': results
        }


def main():
    """Run the evaluation."""
    # Load data and create recommender
    items = load_sample_data()
    recommender = ItemRecommender(items)
    
    # Create evaluator
    evaluator = RecommendationEvaluator(recommender)
    
    # Run controlled evaluation
    results = evaluator.run_controlled_evaluation()
    
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    print("\nEVALUATION METHODOLOGY AND LIMITATIONS:")
    print("-" * 80)
    print("1. Relevance Definition:")
    print("   - Items are considered 'relevant' if their category matches the")
    print("     expected category for the query (e.g., 'textbooks' query →")
    print("     items in 'Textbooks' category are relevant).")
    print("   - This is a simplified proxy. Real relevance requires user interaction")
    print("     data (clicks, saves, purchases, ratings).")
    print("")
    print("2. Precision@K:")
    print("   - Precision@K = (Number of relevant items in top K) / K")
    print("   - Measures how many of the top K recommendations are relevant.")
    print("   - Does not measure user satisfaction or actual usefulness.")
    print("")
    print("3. Recall@K:")
    print("   - Recall@K = (Number of relevant items in top K) / (Total relevant items)")
    print("   - Measures what fraction of all relevant items appear in top K.")
    print("   - With category-based relevance, this may be artificially high.")
    print("")
    print("4. Catalog Coverage:")
    print("   - Coverage = (Distinct items recommended with similarity > 0) /")
    print("               (Total active items in catalog)")
    print("   - Fallback items (similarity = 0) are excluded from coverage.")
    print("   - 100% coverage means all items were recommended across all queries.")
    print("   - Does not indicate recommendation quality or user satisfaction.")
    print("")
    print("5. Limitations:")
    print("   - No ground-truth user interaction data available.")
    print("   - Category matching is a crude relevance proxy.")
    print("   - Small dataset (8 items) limits statistical significance.")
    print("   - Results demonstrate algorithm functionality, not real-world")
    print("     recommendation accuracy or personalization effectiveness.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
