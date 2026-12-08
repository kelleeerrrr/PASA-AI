# Potential Improvements for GBFS

Based on the analysis of why BFS outperformed GBFS on the small (30-item) catalog and why GBFS outperformed BFS on larger catalogs (500, 1000 items), the following improvements are proposed.

## Key Finding: GBFS Scales Better

**Large-Catalog Results:**

| Catalog Size | GBFS P@5 | BFS P@5 | Winner |
|--------------|---------|---------|--------|
| 30 items | 0.5429 | 0.6000 | BFS |
| 100 items | 0.5143 | 0.5143 | Tie |
| 500 items | 0.7143 | 0.4571 | **GBFS** |
| 1000 items | 0.8000 | 0.4571 | **GBFS** |

**Interpretation:** GBFS provides significant value as the marketplace grows. The heuristic guidance becomes more valuable in larger search spaces.

## Proposed Improvement 1: Heuristic-Guided Component Restart

**Weakness Addressed:**
- Current component restart policy selects lowest-ID unvisited item (arbitrary)
- This nullifies GBFS's heuristic advantage during restarts
- With 6 connected components and avg 3-4 restarts per query, this is significant

**Proposed Change:**
Select the unvisited item with the highest heuristic score as the new component root.

**Relevance to PASA:**
- As PASA grows, the number of connected components may increase
- Heuristic-guided restarts would maintain GBFS's advantage across components
- Would improve recommendation quality for queries spanning multiple categories

**Impact on Quality:**
- Expected improvement in Precision@5 and Recall@5
- Would reduce the "arbitrary restart" effect
- Particularly beneficial for diverse queries (e.g., "textbooks" spanning multiple courses)

**Impact on Computational Cost:**
- Requires calculating heuristic for all unvisited items before selecting restart root
- Adds O(n) overhead per restart (where n = unvisited items)
- With 3-4 restarts per query, overhead is manageable
- May be optimized by caching heuristic scores from previous calculations

**Impact on Original Comparison:**
- Would make GBFS even stronger vs BFS
- BFS would still use arbitrary restart (lowest-ID)
- Would need to test both with and without this improvement to isolate the effect

**Testing Approach:**
1. Implement heuristic-guided restart as a variant
2. Compare against current GBFS implementation
3. Test on 30, 100, 500, 1000 item catalogs
4. Measure quality improvement vs computational overhead

---

## Proposed Improvement 2: Adaptive Heuristic Weights

**Weakness Addressed:**
- Current heuristic weights are fixed: 60% keyword, 20% category, 10% course, 10% year
- These weights may not be optimal for all query types or dataset characteristics
- The 60% keyword weight may over-emphasize text similarity at the expense of other factors

**Proposed Change:**
Implement adaptive heuristic weights based on query characteristics:
- For category-specific queries (e.g., "calculus textbook"): increase category weight
- For course-specific queries (e.g., "BSCS materials"): increase course weight
- For general queries: maintain current weights

**Relevance to PASA:**
- PASA users may search with varying specificity
- Some queries are category-focused, others are course-focused
- Adaptive weights would better match user intent

**Impact on Quality:**
- Expected improvement in Precision@5 for specific query types
- Would reduce false positives from keyword-only matching
- Particularly beneficial for queries with ambiguous keywords

**Impact on Computational Cost:**
- Requires query analysis to determine query type
- Minimal overhead (simple keyword/category/course detection)
- No additional graph traversal overhead

**Impact on Original Comparison:**
- Would make GBFS more competitive vs BFS
- BFS does not use heuristics, so this is GBFS-specific improvement
- Would need to test against baseline GBFS to measure improvement

**Testing Approach:**
1. Implement query type classifier (category-focused, course-focused, general)
2. Define weight profiles for each query type
3. Test on diverse query set
4. Compare adaptive weights vs fixed weights

---

## Proposed Improvement 3: Beam Search with Beam Width k

**Weakness Addressed:**
- Current GBFS expands only the best node from the frontier
- This can lead to getting stuck in local optima
- May miss diverse relevant items in different graph regions

**Proposed Change:**
Implement Beam Search variant that keeps top k nodes in the frontier instead of just 1.
- Maintain a priority queue of size k (beam width)
- Expand all k nodes each iteration
- Provides balance between greedy exploration and breadth-first exploration

**Relevance to PASA:**
- PASA users may benefit from diverse recommendations
- Beam search would provide more diverse results than pure GBFS
- Would maintain heuristic guidance while avoiding local optima

**Impact on Quality:**
- Expected improvement in Recall@5 (more diverse exploration)
- May slightly reduce Precision@5 (less focused)
- Would improve coverage of relevant items across graph regions

**Impact on Computational Cost:**
- Increases nodes expanded by factor of k (beam width)
- Increases memory usage (larger frontier)
- Search time increases linearly with beam width
- For k=3, expect ~3x search time

**Impact on Original Comparison:**
- Would create a new variant (Beam Search) distinct from GBFS and BFS
- Would need to test against both GBFS and BFS
- Beam width k becomes a hyperparameter to tune

**Testing Approach:**
1. Implement Beam Search with configurable beam width
2. Test with k=2, k=3, k=5
3. Compare quality vs computational cost
4. Find optimal beam width for PASA dataset

---

## Proposed Improvement 4: Graph Density-Based Threshold Adjustment

**Weakness Addressed:**
- Current Jaccard threshold is fixed at 0.3
- This may be too high for sparse graphs (few edges) or too low for dense graphs (many edges)
- The optimal threshold depends on graph density and dataset characteristics

**Proposed Change:**
Adapt Jaccard threshold based on graph density:
- Calculate graph density before search
- For sparse graphs (density < 0.05): lower threshold to 0.2
- For dense graphs (density > 0.15): raise threshold to 0.4
- For medium graphs: keep 0.3

**Relevance to PASA:**
- As PASA grows, graph density may change
- Different categories may have different connectivity patterns
- Adaptive threshold would maintain optimal graph connectivity

**Impact on Quality:**
- Expected improvement in graph connectivity
- Better graph connectivity improves search effectiveness
- May reduce component restarts

**Impact on Computational Cost:**
- Graph density calculation is O(n + e) (already done)
- Threshold adjustment is O(1)
- No significant overhead
- May reduce search time (fewer restarts)

**Impact on Original Comparison:**
- Would apply to both GBFS and BFS (graph construction is shared)
- Would need to test both algorithms with adaptive threshold
- Would maintain fair comparison

**Testing Approach:**
1. Calculate density thresholds based on catalog analysis
2. Implement adaptive threshold in GraphBuilder
3. Test on 30, 100, 500, 1000 item catalogs
4. Compare fixed vs adaptive threshold

---

## Proposed Improvement 5: Early Termination with Confidence Threshold

**Weakness Addressed:**
- Current search continues until top_k goals are found or frontier exhausted
- May waste time exploring low-heuristic nodes when high-quality results already found
- Particularly problematic for large catalogs

**Proposed Change:**
Implement early termination when confidence threshold is met:
- Track average heuristic score of current goal_list
- If average > threshold (e.g., 0.8) and len(goal_list) >= min_k (e.g., 3), terminate early
- Avoids exploring low-quality regions when good results already found

**Relevance to PASA:**
- Improves response time for high-confidence queries
- Reduces computational cost for simple queries
- Maintains quality for complex queries

**Impact on Quality:**
- May slightly reduce Recall@5 (early termination)
- Should maintain or improve Precision@5 (stops before low-quality results)
- Trade-off between speed and completeness

**Impact on Computational Cost:**
- Significant reduction in search time for high-confidence queries
- Minimal overhead (tracking average heuristic)
- Particularly beneficial for large catalogs (500, 1000 items)

**Impact on Original Comparison:**
- Would apply to both GBFS and BFS
- May benefit GBFS more (heuristic provides confidence signal)
- Would need to test both with and without early termination

**Testing Approach:**
1. Implement confidence threshold as a hyperparameter
2. Test with thresholds 0.7, 0.8, 0.9
3. Measure quality vs speed trade-off
4. Find optimal threshold for PASA use case

---

## Priority Ranking of Improvements

**High Priority (Test First):**
1. **Heuristic-Guided Component Restart** - Addresses fundamental weakness in current implementation
2. **Adaptive Jaccard Threshold** - Applies to both algorithms, improves graph connectivity

**Medium Priority (Test Second):**
3. **Beam Search** - Provides diversity, addresses local optima
4. **Early Termination** - Improves speed for large catalogs

**Low Priority (Test Later):**
5. **Adaptive Heuristic Weights** - Requires query classification, more complex

---

## Testing Strategy

For each improvement:
1. Implement as a separate variant (do not modify base GBFS)
2. Test on 30, 100, 500, 1000 item catalogs
3. Compare against base GBFS and BFS
4. Measure: Precision@5, Recall@5, F1@5, NDCG@5, search time
5. Document trade-offs (quality vs computational cost)
6. Only adopt if quality improvement justifies computational cost

## Conclusion

The current GBFS implementation provides significant value for larger catalogs (500+ items). The proposed improvements address specific weaknesses while maintaining the core heuristic-guided approach. The most impactful improvement is heuristic-guided component restart, which would likely provide the greatest quality improvement with acceptable computational overhead.
