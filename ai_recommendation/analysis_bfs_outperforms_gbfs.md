# Analysis: Why BFS Outperformed GBFS

## Evaluation Evidence

From the rigorous evaluation (30 repetitions, 30-item catalog):

| Metric | GBFS | BFS | Difference |
|--------|------|-----|------------|
| Precision@5 | 0.5429 | 0.6000 | +0.0571 (BFS) |
| Recall@5 | 0.6267 | 0.6650 | +0.0383 (BFS) |
| F1@5 | 0.5645 | 0.6103 | +0.0458 (BFS) |
| NDCG@5 | 0.7185 | 0.7311 | +0.0126 (BFS) |
| Avg search time | 0.0005s | 0.0002s | BFS 2.5x faster |

## Key Findings

### 1. Component Restart Policy Overrides Heuristic Guidance

**Code Evidence (gbfs_recommender.py lines 1130-1167 for GBFS, 1506-1543 for BFS):**

Both algorithms use identical component restart logic:
```python
while len(goal_list) < top_k:
    unvisited_items = [item for item in eligible_items if item.id not in visited]
    if not unvisited_items:
        break
    
    # Select lowest-ID unvisited item as new component root
    new_root = min(unvisited_items, key=lambda x: x.id)
    component_restart_count += 1
```

**Impact:**
- When the frontier is exhausted, both algorithms restart from the lowest-ID unvisited item
- This selection is arbitrary (based on item ID string) and ignores heuristic scores
- GBFS's heuristic guidance is effectively nullified during component restarts
- With 6 connected components and avg 4 restarts per query, component restarts are frequent

**Why this favors BFS:**
- BFS explores breadth-first from each component root
- GBFS explores heuristically from each component root, but then must restart arbitrarily
- The arbitrary restart selection reduces GBFS's advantage

### 2. Small Graph Size Limits Heuristic Advantage

**Graph Statistics:**
- 30 nodes, 57 edges
- Average degree: 3.80
- Density: 0.1310
- 6 connected components

**Impact:**
- Small graph means limited search space
- High connectivity (density 0.131) means many edges per node
- BFS can quickly explore all reachable nodes from seeds
- GBFS's heuristic guidance has limited opportunity to demonstrate value

**Why this favors BFS:**
- BFS's systematic breadth-first exploration covers the graph efficiently
- GBFS's priority queue overhead (O(log n) per operation) provides little benefit
- In small graphs, the overhead of heuristic calculation outweighs benefits

### 3. Seed Selection Already Provides High-Quality Starting Points

**Code Evidence (gbfs_recommender.py lines 400-499):**

Seed selection uses:
1. Primary seeds: keyword_score >= 0.75 (top matches)
2. Fill seeds: positive scores below threshold
3. Attribute matches: category, course, year

**Impact:**
- Seeds are already high-quality items with strong keyword matches
- Both algorithms start from the same high-quality seeds
- BFS explores breadth from these good seeds
- GBFS explores heuristically, but may get stuck in local optima near seeds

**Why this favors BFS:**
- Starting from good seeds, breadth-first exploration naturally finds relevant items
- GBFS may over-explore high-heuristic neighbors at the expense of diverse exploration
- In small graphs, local exploration from good seeds is sufficient

### 4. Heuristic Weights May Not Be Optimal for This Dataset

**Code Evidence (gbfs_recommender.py lines 279, 331):**

Personalized heuristic: `h = (0.6 × keyword_score) + (0.2 × category_score) + (0.1 × course_score) + (0.1 × year_score)`

**Impact:**
- Heavy emphasis on keyword score (60% weight)
- Category, course, year have lower weights
- This may not align with user relevance in the synthetic dataset

**Why this favors BFS:**
- BFS doesn't rely on heuristic weights
- GBFS's heuristic may not accurately reflect true relevance in this dataset
- Incorrect heuristic weights can misguide GBFS toward suboptimal paths

### 5. Priority Queue Overhead Without Benefit

**Code Evidence:**
- GBFS uses `heapq.heappush` and `heapq.heappop` (O(log n) per operation)
- BFS uses `queue.append` and `queue.popleft` (O(1) per operation)

**Impact:**
- GBFS avg search time: 0.0005s
- BFS avg search time: 0.0002s
- BFS is 2.5x faster for search execution

**Why this favors BFS:**
- In small graphs, the O(log n) overhead is significant
- GBFS pays overhead without proportional quality benefit
- BFS achieves better quality with lower computational cost

## Query-Level Analysis

Looking at the query-level results:

| Query | GBFS P@5 | BFS P@5 | Difference |
|-------|---------|---------|------------|
| calculus textbook | 0.600 | 0.800 | +0.200 (BFS) |
| scientific calculator | 0.800 | 0.800 | Tie |
| drafting tools engineering drawing | 0.600 | 0.600 | Tie |
| laboratory gown lab coat | 0.600 | 0.600 | Tie |
| PE uniform physical education | 0.600 | 0.600 | Tie |
| computer science programming textbook | 0.200 | 0.400 | +0.200 (BFS) |
| school supplies notebooks pens | 0.400 | 0.400 | Tie |

**Observations:**
- BFS outperforms GBFS on 2/7 queries
- 5/7 queries are ties or near-ties
- The differences are in queries with diverse relevant items (calculus textbook, computer science programming textbook)

**Interpretation:**
- When relevant items are concentrated in one category (e.g., calculators, lab gowns), both algorithms perform similarly
- When relevant items are diverse (e.g., textbooks across categories), BFS's breadth-first exploration finds more relevant items
- GBFS's heuristic may over-focus on specific keyword matches and miss diverse relevant items

## Traversal Order Differences

**GBFS Traversal:**
1. Start from seeds (highest keyword scores)
2. Expand highest-heuristic neighbors first
3. Use priority queue to always expand best heuristic
4. Restart from lowest-ID unvisited when frontier exhausted

**BFS Traversal:**
1. Start from seeds (highest keyword scores)
2. Expand neighbors in FIFO order (breadth-first)
3. Systematically explore graph level by level
4. Restart from lowest-ID unvisited when frontier exhausted

**Key Difference:**
- GBFS prioritizes heuristic score over exploration breadth
- BFS prioritizes exploration breadth over heuristic score
- In small, dense graphs, breadth-first exploration is more effective

## Conclusion

BFS outperformed GBFS in this evaluation because:

1. **Component restart policy is arbitrary (lowest-ID)** - This nullifies GBFS's heuristic advantage during restarts
2. **Small graph size (30 nodes)** - Limited search space reduces heuristic benefit
3. **High-quality seeds** - Both start from good seeds, reducing need for heuristic guidance
4. **Heuristic weights may be suboptimal** - 60% keyword weight may not reflect true relevance
5. **Priority queue overhead** - O(log n) operations without proportional quality benefit

The fundamental issue is that GBFS is designed for large search spaces where heuristic guidance provides significant benefit. In a small, dense graph with high-quality seeds, BFS's systematic breadth-first exploration is more effective and efficient.

## Implications for PASA

As PASA grows (more listings, larger graph), GBFS may provide more value:
- Larger graphs increase search space
- Heuristic guidance becomes more valuable
- Component restarts become less frequent (larger components)
- Priority queue overhead becomes less significant relative to graph size

However, the current component restart policy (lowest-ID) should be reconsidered to better leverage heuristic guidance.
