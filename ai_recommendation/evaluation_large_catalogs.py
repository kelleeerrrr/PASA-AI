"""
Large-Catalog GBFS vs BFS Evaluation

Evaluates GBFS vs BFS on larger synthetic catalogs (100, 500, 1000 items).
Uses synthetic relevance judgments based on keyword matching.

NOTE: Relevance judgments are SYNTHETIC and should be clearly labeled as such.
They are NOT from real user behavior.
"""

import time
import math
import statistics
from typing import List, Dict, Set, Tuple

try:
    from ai_recommendation.gbfs_recommender import GBFSRecommender, BFSRecommender, Recommendation, SearchStats
    from ai_recommendation.data_loader import Item
except ImportError:
    from gbfs_recommender import GBFSRecommender, BFSRecommender, Recommendation, SearchStats
    from data_loader import Item

# Import synthetic catalogs
try:
    from synthetic_catalog_100 import load_synthetic_catalog_100
    from synthetic_catalog_500 import load_synthetic_catalog_500
    from synthetic_catalog_1000 import load_synthetic_catalog_1000
except ImportError:
    print("Warning: Synthetic catalog files not found. Run synthetic_catalog_generator.py first.")
    load_synthetic_catalog_100 = None
    load_synthetic_catalog_500 = None
    load_synthetic_catalog_1000 = None


class LargeCatalogEvaluator:
    """Evaluates GBFS vs BFS on large synthetic catalogs."""
    
    def __init__(self, items: List):
        """Initialize evaluator with catalog items."""
        self.items = items
        self.gbfs = GBFSRecommender(items)
        self.bfs = BFSRecommender(items)
    
    def precision_at_k(self, recommendations: List[Recommendation], relevant_items: Set[str], k: int) -> float:
        """Precision@K = (relevant items in top K) / K"""
        if k <= 0 or not recommendations:
            return 0.0
        
        top_k = recommendations[:k]
        relevant_count = sum(1 for rec in top_k if rec.item.id in relevant_items)
        
        return relevant_count / k
    
    def recall_at_k(self, recommendations: List[Recommendation], relevant_items: Set[str], k: int) -> float:
        """Recall@K = (relevant items in top K) / (total relevant items)"""
        if not relevant_items:
            return 0.0
        
        top_k = recommendations[:k]
        relevant_count = sum(1 for rec in top_k if rec.item.id in relevant_items)
        
        return relevant_count / len(relevant_items)
    
    def f1_at_k(self, recommendations: List[Recommendation], relevant_items: Set[str], k: int) -> float:
        """F1@K = 2 * (Precision@K * Recall@K) / (Precision@K + Recall@K)"""
        precision = self.precision_at_k(recommendations, relevant_items, k)
        recall = self.recall_at_k(recommendations, relevant_items, k)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    def ndcg_at_k(self, recommendations: List[Recommendation], relevance_labels: Dict[str, int], k: int) -> float:
        """NDCG@K = DCG@K / IDCG@K (using graded relevance 0, 1, 2)"""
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
    
    def evaluate_algorithm(
        self,
        algorithm: str,
        query: str,
        relevance_labels: Dict[str, int],
        top_k: int = 5
    ) -> Dict:
        """
        Evaluate a single algorithm on a single query.
        
        Args:
            algorithm: "gbfs" or "bfs"
            query: Query string
            relevance_labels: Dictionary mapping item IDs to relevance scores (0, 1, 2)
            top_k: Number of recommendations to request
            
        Returns:
            Dictionary with metrics and statistics
        """
        # Select algorithm
        if algorithm == "gbfs":
            recommender = self.gbfs
        elif algorithm == "bfs":
            recommender = self.bfs
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        
        # Get recommendations
        recommendations, stats = recommender.recommend(
            user_interest=query,
            top_k=top_k
        )
        
        # Convert relevance labels to binary set (score >= 1)
        relevant_items = {item_id for item_id, rel in relevance_labels.items() if rel >= 1}
        
        # Calculate metrics
        result = {
            'algorithm': algorithm,
            'query': query,
            'num_recommendations': len(recommendations),
            'num_relevant_items': len(relevant_items),
        }
        
        # Quality metrics at K=5
        result['precision@5'] = self.precision_at_k(recommendations, relevant_items, 5)
        result['recall@5'] = self.recall_at_k(recommendations, relevant_items, 5)
        result['f1@5'] = self.f1_at_k(recommendations, relevant_items, 5)
        result['ndcg@5'] = self.ndcg_at_k(recommendations, relevance_labels, 5)
        
        # Performance statistics
        result['preprocessing_time'] = stats.preprocessing_time
        result['search_time'] = stats.search_time
        result['total_time'] = stats.total_time
        result['nodes_generated'] = stats.nodes_generated
        result['nodes_popped'] = stats.nodes_popped
        result['unique_nodes_visited'] = stats.unique_nodes_visited
        result['component_restarts'] = stats.component_restart_count
        
        # Graph statistics
        result['graph_node_count'] = stats.graph_node_count
        result['graph_edge_count'] = stats.graph_edge_count
        result['graph_average_degree'] = stats.graph_average_degree
        result['graph_max_degree'] = stats.graph_max_degree
        result['graph_density'] = stats.graph_density
        result['graph_component_count'] = stats.graph_connected_component_count
        
        return result
    
    def run_comparison(self, queries: List[str], relevance_judgments: Dict[str, Dict[str, int]]) -> Dict:
        """
        Run GBFS vs BFS comparison on all queries.
        
        Args:
            queries: List of query strings
            relevance_judgments: Dictionary mapping queries to relevance judgments
            
        Returns:
            Dictionary with comparison results
        """
        print(f"\nCatalog size: {len(self.items)} items")
        print(f"Number of evaluation queries: {len(queries)}")
        
        # Run evaluation
        all_results = []
        gbfs_results = []
        bfs_results = []
        
        for query in queries:
            relevance_labels = relevance_judgments.get(query, {})
            print(f"\nEvaluating query: '{query}'")
            
            # Run GBFS
            gbfs_result = self.evaluate_algorithm("gbfs", query, relevance_labels, top_k=5)
            gbfs_results.append(gbfs_result)
            all_results.append(gbfs_result)
            
            print(f"  GBFS: {gbfs_result['num_recommendations']} recs, P@5={gbfs_result['precision@5']:.3f}, R@5={gbfs_result['recall@5']:.3f}, F1@5={gbfs_result['f1@5']:.3f}, NDCG@5={gbfs_result['ndcg@5']:.3f}")
            print(f"        Time: {gbfs_result['total_time']:.4f}s (prep={gbfs_result['preprocessing_time']:.4f}s, search={gbfs_result['search_time']:.4f}s)")
            print(f"        Nodes: gen={gbfs_result['nodes_generated']}, pop={gbfs_result['nodes_popped']}, visited={gbfs_result['unique_nodes_visited']}")
            
            # Run BFS
            bfs_result = self.evaluate_algorithm("bfs", query, relevance_labels, top_k=5)
            bfs_results.append(bfs_result)
            all_results.append(bfs_result)
            
            print(f"  BFS:  {bfs_result['num_recommendations']} recs, P@5={bfs_result['precision@5']:.3f}, R@5={bfs_result['recall@5']:.3f}, F1@5={bfs_result['f1@5']:.3f}, NDCG@5={bfs_result['ndcg@5']:.3f}")
            print(f"        Time: {bfs_result['total_time']:.4f}s (prep={bfs_result['preprocessing_time']:.4f}s, search={bfs_result['search_time']:.4f}s)")
            print(f"        Nodes: gen={bfs_result['nodes_generated']}, pop={bfs_result['nodes_popped']}, visited={bfs_result['unique_nodes_visited']}")
        
        # Calculate aggregate statistics (macro-averaging)
        gbfs_agg = self._aggregate_results(gbfs_results)
        bfs_agg = self._aggregate_results(bfs_results)
        
        # Recommendation list length statistics
        gbfs_rec_lengths = [r['num_recommendations'] for r in gbfs_results]
        bfs_rec_lengths = [r['num_recommendations'] for r in bfs_results]
        
        gbfs_mean_rec_len = statistics.mean(gbfs_rec_lengths)
        bfs_mean_rec_len = statistics.mean(bfs_rec_lengths)
        
        gbfs_fewer_than_5 = sum(1 for l in gbfs_rec_lengths if l < 5)
        bfs_fewer_than_5 = sum(1 for l in bfs_rec_lengths if l < 5)
        
        gbfs_empty_rate = sum(1 for l in gbfs_rec_lengths if l == 0) / len(gbfs_rec_lengths)
        bfs_empty_rate = sum(1 for l in bfs_rec_lengths if l == 0) / len(bfs_rec_lengths)
        
        # Print aggregate results
        print("\n" + "=" * 80)
        print("AGGREGATE RESULTS (Macro-Averaging)")
        print("=" * 80)
        
        print("\nGBFS:")
        print(f"  Precision@5: {gbfs_agg['precision@5']:.4f}")
        print(f"  Recall@5: {gbfs_agg['recall@5']:.4f}")
        print(f"  F1@5: {gbfs_agg['f1@5']:.4f}")
        print(f"  NDCG@5: {gbfs_agg['ndcg@5']:.4f}")
        print(f"  Mean rec length: {gbfs_mean_rec_len:.2f}")
        print(f"  Queries with <5 recs: {gbfs_fewer_than_5}/{len(gbfs_results)} ({gbfs_fewer_than_5/len(gbfs_results)*100:.1f}%)")
        print(f"  Empty recommendation rate: {gbfs_empty_rate:.2%}")
        print(f"  Avg preprocessing time: {gbfs_agg['preprocessing_time']:.4f}s")
        print(f"  Avg search time: {gbfs_agg['search_time']:.4f}s")
        print(f"  Avg total time: {gbfs_agg['total_time']:.4f}s")
        print(f"  Avg nodes generated: {gbfs_agg['nodes_generated']:.1f}")
        print(f"  Avg nodes popped: {gbfs_agg['nodes_popped']:.1f}")
        print(f"  Avg unique nodes visited: {gbfs_agg['unique_nodes_visited']:.1f}")
        print(f"  Avg component restarts: {gbfs_agg['component_restarts']:.2f}")
        
        print("\nBFS:")
        print(f"  Precision@5: {bfs_agg['precision@5']:.4f}")
        print(f"  Recall@5: {bfs_agg['recall@5']:.4f}")
        print(f"  F1@5: {bfs_agg['f1@5']:.4f}")
        print(f"  NDCG@5: {bfs_agg['ndcg@5']:.4f}")
        print(f"  Mean rec length: {bfs_mean_rec_len:.2f}")
        print(f"  Queries with <5 recs: {bfs_fewer_than_5}/{len(bfs_results)} ({bfs_fewer_than_5/len(bfs_results)*100:.1f}%)")
        print(f"  Empty recommendation rate: {bfs_empty_rate:.2%}")
        print(f"  Avg preprocessing time: {bfs_agg['preprocessing_time']:.4f}s")
        print(f"  Avg search time: {bfs_agg['search_time']:.4f}s")
        print(f"  Avg total time: {bfs_agg['total_time']:.4f}s")
        print(f"  Avg nodes generated: {bfs_agg['nodes_generated']:.1f}")
        print(f"  Avg nodes popped: {bfs_agg['nodes_popped']:.1f}")
        print(f"  Avg unique nodes visited: {bfs_agg['unique_nodes_visited']:.1f}")
        print(f"  Avg component restarts: {bfs_agg['component_restarts']:.2f}")
        
        # Graph statistics (should be identical for both)
        print("\nGraph Statistics (should be identical for GBFS and BFS):")
        print(f"  Node count: {gbfs_agg['graph_node_count']}")
        print(f"  Edge count: {gbfs_agg['graph_edge_count']}")
        print(f"  Average degree: {gbfs_agg['graph_average_degree']:.2f}")
        print(f"  Max degree: {gbfs_agg['graph_max_degree']}")
        print(f"  Graph density: {gbfs_agg['graph_density']:.4f}")
        print(f"  Connected components: {gbfs_agg['graph_component_count']}")
        
        return {
            'gbfs_aggregate': gbfs_agg,
            'bfs_aggregate': bfs_agg,
            'gbfs_mean_rec_length': gbfs_mean_rec_len,
            'bfs_mean_rec_length': bfs_mean_rec_len,
            'gbfs_fewer_than_5': gbfs_fewer_than_5,
            'bfs_fewer_than_5': bfs_fewer_than_5,
            'gbfs_empty_rate': gbfs_empty_rate,
            'bfs_empty_rate': bfs_empty_rate,
            'detailed_results': all_results
        }
    
    def _aggregate_results(self, results: List[Dict]) -> Dict:
        """Calculate aggregate statistics across all results (macro-averaging)."""
        metrics = [
            'precision@5', 'recall@5', 'f1@5', 'ndcg@5',
            'preprocessing_time', 'search_time', 'total_time',
            'nodes_generated', 'nodes_popped', 'unique_nodes_visited', 'component_restarts',
            'graph_node_count', 'graph_edge_count', 'graph_average_degree',
            'graph_max_degree', 'graph_density', 'graph_component_count'
        ]
        
        agg = {}
        for metric in metrics:
            values = [r[metric] for r in results]
            agg[metric] = statistics.mean(values)
        
        return agg


def main():
    """Run large-catalog GBFS vs BFS evaluation."""
    print("\n" + "=" * 80)
    print("LARGE-CATALOG GBFS vs BFS EVALUATION")
    print("=" * 80)
    
    # Test queries (same as original evaluation)
    queries = [
        "calculus textbook",
        "scientific calculator",
        "drafting tools engineering drawing",
        "laboratory gown lab coat",
        "PE uniform physical education",
        "computer science programming textbook",
        "school supplies notebooks pens",
    ]
    
    # Catalog sizes to test
    catalog_configs = [
        (100, load_synthetic_catalog_100),
        (500, load_synthetic_catalog_500),
        (1000, load_synthetic_catalog_1000),
    ]
    
    all_results = {}
    
    for size, load_func in catalog_configs:
        if load_func is None:
            print(f"\nSkipping {size} items (catalog file not found)")
            continue
        
        print("\n" + "=" * 80)
        print(f"EVALUATING CATALOG SIZE: {size} ITEMS")
        print("=" * 80)
        
        # Load catalog
        items = load_func()
        print(f"Loaded {len(items)} items from synthetic catalog")
        
        # Generate synthetic relevance judgments
        try:
            from synthetic_catalog_generator import generate_synthetic_relevance_judgments
            relevance_judgments = generate_synthetic_relevance_judgments(items, queries, random_seed=42)
            print(f"Generated synthetic relevance judgments for {len(queries)} queries")
        except ImportError:
            print("Warning: Could not generate synthetic relevance judgments")
            relevance_judgments = {q: {} for q in queries}
        
        # Initialize evaluator
        evaluator = LargeCatalogEvaluator(items)
        
        # Run comparison
        results = evaluator.run_comparison(queries, relevance_judgments)
        all_results[size] = results
    
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    print("\nMETRIC DEFINITIONS:")
    print("-" * 80)
    print("Binary relevance (for Precision@5, Recall@5, F1@5): score >= 1")
    print("Graded relevance (for NDCG@5): 0 = not relevant, 1 = partially relevant, 2 = highly relevant")
    print("Precision@5 = (relevant items in top 5) / 5")
    print("Recall@5 = (relevant items in top 5) / (total relevant items)")
    print("F1@5 = 2 * (Precision@5 * Recall@5) / (Precision@5 + Recall@5)")
    print("NDCG@5 = DCG@5 / IDCG@5 (using graded relevance)")
    print("\nAGGREGATION METHOD:")
    print("-" * 80)
    print("Macro-averaging: Calculate metrics per query, then take arithmetic mean across queries")
    print("\nFAIRNESS GUARANTEES:")
    print("-" * 80)
    print("- GBFS and BFS use identical preprocessing (hard constraints, seed selection)")
    print("- GBFS and BFS use identical graph construction (Jaccard threshold = 0.3)")
    print("- GBFS and BFS use identical relevance checking")
    print("- GBFS and BFS use identical component restart policy")
    print("- Only difference: frontier ordering (priority queue vs FIFO)")
    print("\nLIMITATIONS:")
    print("-" * 80)
    print("- Synthetic catalogs (not real marketplace data)")
    print("- Synthetic relevance judgments (not from user behavior)")
    print("- Relevance based on keyword matching, not user satisfaction")
    print("- Do not claim synthetic results represent real user satisfaction")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
