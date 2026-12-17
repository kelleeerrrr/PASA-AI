"""
Evaluation metrics for the PASA AI Recommendation System.
Includes precision@K, recall@K, F1@K, NDCG@K, hit rate@K, coverage, and similarity score analysis.
"""

import time
import math
import numpy as np
from typing import List, Dict, Set, Optional
from collections import defaultdict

try:
    from ai_recommendation.recommender import ItemRecommender, Recommendation
    from ai_recommendation.data_loader import Item, load_sample_data
    from ai_recommendation.evaluation_dataset import load_evaluation_catalog, get_manual_relevance_judgments
except ImportError:
    from recommender import ItemRecommender, Recommendation
    from data_loader import Item, load_sample_data
    from evaluation_dataset import load_evaluation_catalog, get_manual_relevance_judgments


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

    def f1_at_k(self, recommendations: List[Recommendation], relevant_items: Set[str], k: int) -> float:
        """
        Calculate F1@K (harmonic mean of Precision@K and Recall@K).
        
        F1@K = 2 * (Precision@K * Recall@K) / (Precision@K + Recall@K)
        
        Args:
            recommendations: List of ranked recommendations
            relevant_items: Set of item IDs that are considered relevant
            k: The cutoff rank
            
        Returns:
            F1@K score (0.0 to 1.0)
        """
        precision = self.precision_at_k(recommendations, relevant_items, k)
        recall = self.recall_at_k(recommendations, relevant_items, k)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)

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

    def hit_rate_at_k(self, recommendations: List[Recommendation], relevant_items: Set[str], k: int) -> float:
        """
        Calculate Hit Rate@K.
        
        Hit Rate@K = 1 if at least one relevant item appears in top K, else 0
        
        Args:
            recommendations: List of ranked recommendations
            relevant_items: Set of item IDs that are considered relevant
            k: The cutoff rank
            
        Returns:
            Hit Rate@K score (0.0 or 1.0)
        """
        if not relevant_items:
            return 0.0
        
        top_k = recommendations[:k]
        has_relevant = any(rec.item.id in relevant_items for rec in top_k)
        
        return 1.0 if has_relevant else 0.0

    def ndcg_at_k(self, recommendations: List[Recommendation], relevance_labels: Dict[str, int], k: int) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain (NDCG@K).
        
        DCG@K = sum(relevance_i / log2(i + 1)) for i in 1..K
        IDCG@K = DCG@K with ideal ranking (relevance sorted descending)
        NDCG@K = DCG@K / IDCG@K
        
        Args:
            recommendations: List of ranked recommendations
            relevance_labels: Dictionary mapping item IDs to relevance scores (0, 1, 2)
            k: The cutoff rank
            
        Returns:
            NDCG@K score (0.0 to 1.0)
        """
        if not recommendations:
            return 0.0
        
        top_k = recommendations[:k]
        
        # Calculate DCG
        dcg = 0.0
        for i, rec in enumerate(top_k, start=1):
            relevance = relevance_labels.get(rec.item.id, 0)
            dcg += relevance / math.log2(i + 1)
        
        # Calculate IDCG (ideal DCG)
        ideal_relevances = sorted(relevance_labels.values(), reverse=True)
        idcg = 0.0
        for i, rel in enumerate(ideal_relevances[:k], start=1):
            idcg += rel / math.log2(i + 1)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg

    def evaluate_query(
        self,
        user_interest: str,
        relevant_categories: Set[str],
        k_values: List[int] = [5, 10],
        relevance_labels: Optional[Dict[str, int]] = None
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
        
        # Calculate precision@K, recall@K, f1@K, and hit_rate@K for each K
        for k in k_values:
            results[f'precision@{k}'] = self.precision_at_k(recommendations, relevant_items, k)
            results[f'recall@{k}'] = self.recall_at_k(recommendations, relevant_items, k)
            results[f'f1@{k}'] = self.f1_at_k(recommendations, relevant_items, k)
            results[f'hit_rate@{k}'] = self.hit_rate_at_k(recommendations, relevant_items, k)
        
        # Calculate NDCG@K if graded relevance labels are provided
        if relevance_labels:
            for k in k_values:
                results[f'ndcg@{k}'] = self.ndcg_at_k(recommendations, relevance_labels, k)
        
        return results

    def run_controlled_evaluation(self, random_seed: int = 42) -> Dict:
        """
        Run a controlled evaluation with predefined test cases.
        
        Args:
            random_seed: Fixed seed for reproducibility
            
        Returns:
            Dictionary with overall evaluation results
        """
        # Set random seed for reproducibility
        np.random.seed(random_seed)
        
        print("\n" + "=" * 80)
        print("CONTROLLED EVALUATION (CATEGORY-BASED PROXY)")
        print("=" * 80)
        print(f"Random seed: {random_seed}")
        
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
            print(f"  F1@5: {result['f1@5']:.4f}")
            print(f"  Hit Rate@5: {result['hit_rate@5']:.4f}")
            print(f"  Precision@10: {result['precision@10']:.4f}")
            print(f"  Recall@10: {result['recall@10']:.4f}")
            print(f"  F1@10: {result['f1@10']:.4f}")
            print(f"  Hit Rate@10: {result['hit_rate@10']:.4f}")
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
        avg_f1_5 = sum(r['f1@5'] for r in results) / len(results)
        avg_hit_rate_5 = sum(r['hit_rate@5'] for r in results) / len(results)
        avg_precision_10 = sum(r['precision@10'] for r in results) / len(results)
        avg_recall_10 = sum(r['recall@10'] for r in results) / len(results)
        avg_f1_10 = sum(r['f1@10'] for r in results) / len(results)
        avg_hit_rate_10 = sum(r['hit_rate@10'] for r in results) / len(results)
        avg_exec_time = sum(r['execution_time'] for r in results) / len(results)
        
        print("\n" + "=" * 80)
        print("OVERALL RESULTS (CATEGORY-BASED PROXY)")
        print("=" * 80)
        print(f"Catalog Coverage: {coverage:.4f} ({coverage * 100:.2f}%)")
        print(f"Average Precision@5: {avg_precision_5:.4f}")
        print(f"Average Recall@5: {avg_recall_5:.4f}")
        print(f"Average F1@5: {avg_f1_5:.4f}")
        print(f"Average Hit Rate@5: {avg_hit_rate_5:.4f}")
        print(f"Average Precision@10: {avg_precision_10:.4f}")
        print(f"Average Recall@10: {avg_recall_10:.4f}")
        print(f"Average F1@10: {avg_f1_10:.4f}")
        print(f"Average Hit Rate@10: {avg_hit_rate_10:.4f}")
        print(f"Average Execution Time: {avg_exec_time:.4f}s")
        
        return {
            'coverage': coverage,
            'avg_precision_5': avg_precision_5,
            'avg_recall_5': avg_recall_5,
            'avg_f1_5': avg_f1_5,
            'avg_hit_rate_5': avg_hit_rate_5,
            'avg_precision_10': avg_precision_10,
            'avg_recall_10': avg_recall_10,
            'avg_f1_10': avg_f1_10,
            'avg_hit_rate_10': avg_hit_rate_10,
            'avg_execution_time': avg_exec_time,
            'detailed_results': results
        }

    def run_manual_relevance_evaluation(self, random_seed: int = 42) -> Dict:
        """
        Run evaluation with manually reviewed relevance judgments.
        
        This uses the evaluation catalog and manually created relevance labels
        for a more meaningful evaluation than category-based proxy.
        
        Args:
            random_seed: Fixed seed for reproducibility
            
        Returns:
            Dictionary with overall evaluation results
        """
        # Set random seed for reproducibility
        np.random.seed(random_seed)
        
        print("\n" + "=" * 80)
        print("MANUAL RELEVANCE EVALUATION")
        print("=" * 80)
        print(f"Random seed: {random_seed}")
        
        # Load evaluation catalog
        eval_items = load_evaluation_catalog()
        print(f"Evaluation catalog size: {len(eval_items)} items")
        
        # Create a new recommender with evaluation catalog
        eval_recommender = ItemRecommender(eval_items)
        
        # Get manual relevance judgments
        relevance_judgments = get_manual_relevance_judgments()
        
        print(f"Number of evaluation queries: {len(relevance_judgments)}")
        
        results = []
        recommendation_sets = []
        
        for query, relevance_labels in relevance_judgments.items():
            print(f"\nEvaluating query: '{query}'")
            
            # Get recommendations
            recommendations, exec_time = eval_recommender.recommend(
                user_interest=query,
                top_k=10
            )
            
            # Convert relevance labels to binary set for precision/recall/hit_rate
            relevant_items = {item_id for item_id, rel in relevance_labels.items() if rel > 0}
            
            # Calculate metrics
            result = {
                'query': query,
                'execution_time': exec_time,
                'num_recommendations': len(recommendations),
                'num_relevant_items': len(relevant_items),
                'num_highly_relevant': sum(1 for rel in relevance_labels.values() if rel == 2),
                'num_partially_relevant': sum(1 for rel in relevance_labels.values() if rel == 1),
                'similarity_stats': self.average_similarity_score(recommendations)
            }
            
            # Calculate metrics for K=5 and K=10
            for k in [5, 10]:
                result[f'precision@{k}'] = self.precision_at_k(recommendations, relevant_items, k)
                result[f'recall@{k}'] = self.recall_at_k(recommendations, relevant_items, k)
                result[f'f1@{k}'] = self.f1_at_k(recommendations, relevant_items, k)
                result[f'hit_rate@{k}'] = self.hit_rate_at_k(recommendations, relevant_items, k)
                result[f'ndcg@{k}'] = self.ndcg_at_k(recommendations, relevance_labels, k)
            
            results.append(result)
            recommendation_sets.append(recommendations)
            
            print(f"  Execution time: {result['execution_time']:.4f}s")
            print(f"  Precision@5: {result['precision@5']:.4f}")
            print(f"  Recall@5: {result['recall@5']:.4f}")
            print(f"  F1@5: {result['f1@5']:.4f}")
            print(f"  Hit Rate@5: {result['hit_rate@5']:.4f}")
            print(f"  NDCG@5: {result['ndcg@5']:.4f}")
            print(f"  Precision@10: {result['precision@10']:.4f}")
            print(f"  Recall@10: {result['recall@10']:.4f}")
            print(f"  F1@10: {result['f1@10']:.4f}")
            print(f"  Hit Rate@10: {result['hit_rate@10']:.4f}")
            print(f"  NDCG@10: {result['ndcg@10']:.4f}")
            print(f"  Avg similarity: {result['similarity_stats']['mean']:.4f}")
        
        # Calculate overall coverage
        all_items = eval_recommender._active_items
        coverage = self.coverage(all_items, recommendation_sets)
        
        print(f"\nCoverage calculation details:")
        print(f"  Total active items in catalog: {len(all_items)}")
        print(f"  Distinct items recommended (similarity > 0): {len(set().union(*[set([rec.item.id for rec in recs if rec.similarity_score > 0]) for recs in recommendation_sets]))}")
        print(f"  Coverage: {coverage:.4f}")
        
        # Calculate average metrics across all test cases
        avg_precision_5 = sum(r['precision@5'] for r in results) / len(results)
        avg_recall_5 = sum(r['recall@5'] for r in results) / len(results)
        avg_f1_5 = sum(r['f1@5'] for r in results) / len(results)
        avg_hit_rate_5 = sum(r['hit_rate@5'] for r in results) / len(results)
        avg_ndcg_5 = sum(r['ndcg@5'] for r in results) / len(results)
        avg_precision_10 = sum(r['precision@10'] for r in results) / len(results)
        avg_recall_10 = sum(r['recall@10'] for r in results) / len(results)
        avg_f1_10 = sum(r['f1@10'] for r in results) / len(results)
        avg_hit_rate_10 = sum(r['hit_rate@10'] for r in results) / len(results)
        avg_ndcg_10 = sum(r['ndcg@10'] for r in results) / len(results)
        avg_exec_time = sum(r['execution_time'] for r in results) / len(results)
        
        print("\n" + "=" * 80)
        print("OVERALL RESULTS (MANUAL RELEVANCE)")
        print("=" * 80)
        print(f"Catalog Coverage: {coverage:.4f} ({coverage * 100:.2f}%)")
        print(f"Average Precision@5: {avg_precision_5:.4f}")
        print(f"Average Recall@5: {avg_recall_5:.4f}")
        print(f"Average F1@5: {avg_f1_5:.4f}")
        print(f"Average Hit Rate@5: {avg_hit_rate_5:.4f}")
        print(f"Average NDCG@5: {avg_ndcg_5:.4f}")
        print(f"Average Precision@10: {avg_precision_10:.4f}")
        print(f"Average Recall@10: {avg_recall_10:.4f}")
        print(f"Average F1@10: {avg_f1_10:.4f}")
        print(f"Average Hit Rate@10: {avg_hit_rate_10:.4f}")
        print(f"Average NDCG@10: {avg_ndcg_10:.4f}")
        print(f"Average Execution Time: {avg_exec_time:.4f}s")
        
        return {
            'coverage': coverage,
            'avg_precision_5': avg_precision_5,
            'avg_recall_5': avg_recall_5,
            'avg_f1_5': avg_f1_5,
            'avg_hit_rate_5': avg_hit_rate_5,
            'avg_ndcg_5': avg_ndcg_5,
            'avg_precision_10': avg_precision_10,
            'avg_recall_10': avg_recall_10,
            'avg_f1_10': avg_f1_10,
            'avg_hit_rate_10': avg_hit_rate_10,
            'avg_ndcg_10': avg_ndcg_10,
            'avg_execution_time': avg_exec_time,
            'detailed_results': results
        }


def main():
    """Run both category-based proxy and manual relevance evaluations."""
    print("\n" + "=" * 80)
    print("PASA AI RECOMMENDATION SYSTEM - EVALUATION")
    print("=" * 80)
    
    # Part 1: Category-based proxy evaluation (original sample data)
    print("\n" + "=" * 80)
    print("PART 1: CATEGORY-BASED PROXY EVALUATION")
    print("=" * 80)
    print("Using original sample data (8 items)")
    print("Relevance defined by category matching")
    
    items = load_sample_data()
    recommender = ItemRecommender(items)
    evaluator = RecommendationEvaluator(recommender)
    proxy_results = evaluator.run_controlled_evaluation(random_seed=42)
    
    # Part 2: Manual relevance evaluation (evaluation catalog)
    print("\n" + "=" * 80)
    print("PART 2: MANUAL RELEVANCE EVALUATION")
    print("=" * 80)
    print("Using evaluation catalog (30 synthetic items)")
    print("Relevance defined by manual project team judgments")
    
    manual_results = evaluator.run_manual_relevance_evaluation(random_seed=42)
    
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    print("\nEVALUATION METHODOLOGY AND LIMITATIONS:")
    print("-" * 80)
    print("PART 1: CATEGORY-BASED PROXY EVALUATION")
    print("-" * 80)
    print("1. Relevance Definition:")
    print("   - Items are considered 'relevant' if their category matches the")
    print("     expected category for the query (e.g., 'textbooks' query →")
    print("     items in 'Textbooks' category are relevant).")
    print("   - This is a simplified proxy. Real relevance requires user interaction")
    print("     data (clicks, saves, purchases, ratings).")
    print("")
    print("2. Dataset:")
    print("   - Original sample data: 8 items")
    print("   - 5 evaluation queries")
    print("")
    print("3. Limitations:")
    print("   - Category matching is a crude relevance proxy.")
    print("   - Small dataset limits statistical significance.")
    print("   - Results demonstrate algorithm functionality, not real-world")
    print("     recommendation accuracy.")
    print("")
    print("PART 2: MANUAL RELEVANCE EVALUATION")
    print("-" * 80)
    print("1. Relevance Definition:")
    print("   - Items are rated on a 3-point scale:")
    print("     0 = Not relevant")
    print("     1 = Partially relevant")
    print("     2 = Highly relevant")
    print("   - Relevance judgments were manually created by the project team.")
    print("   - These are NOT derived from actual user behavior.")
    print("")
    print("2. Dataset:")
    print("   - Evaluation catalog: 30 synthetic items (created for evaluation)")
    print("   - 7 evaluation queries")
    print("   - Relevance judgments cover all catalog items for each query")
    print("")
    print("3. Metric Definitions:")
    print("   - Precision@K = (Number of relevant items in top K) / K")
    print("   - Recall@K = (Number of relevant items in top K) / (Total relevant items)")
    print("   - F1@K = 2 * (Precision@K * Recall@K) / (Precision@K + Recall@K)")
    print("   - Hit Rate@K = 1 if at least one relevant item in top K, else 0")
    print("   - NDCG@K = DCG@K / IDCG@K (uses graded relevance)")
    print("   - Coverage = (Distinct items recommended) / (Total items)")
    print("")
    print("4. Limitations:")
    print("   - Synthetic catalog, not real marketplace data.")
    print("   - Manual relevance judgments may have subjectivity bias.")
    print("   - No controlled comparison with TF-IDF or other baselines.")
    print("   - Small dataset (30 items) limits statistical significance.")
    print("   - Results demonstrate algorithm functionality, not proven")
    print("     recommendation quality improvement over alternatives.")
    print("")
    print("5. Reproducibility:")
    print("   - Fixed random seed (42) ensures deterministic results.")
    print("   - Repeated runs with same inputs produce identical outputs.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
