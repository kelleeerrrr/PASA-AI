<div align="center">

# PASA

### Pass it on. Save a semester.

A student-to-student marketplace for textbooks, uniforms, lab gowns, calculators, and drafting tools.<br>
Buy it, swap it, or get it for free, straight from a classmate.

<br>

![Flutter](https://img.shields.io/badge/Flutter-02569B?style=flat-square&logo=flutter&logoColor=white)
![Dart](https://img.shields.io/badge/Dart-3.14+-0175C2?style=flat-square&logo=dart&logoColor=white)
![Supabase](https://img.shields.io/badge/Supabase-groundwork-3ECF8E?style=flat-square&logo=supabase&logoColor=white)
![Status](https://img.shields.io/badge/status-prototype-orange?style=flat-square)
![Android](https://img.shields.io/badge/Android-3DDC84?style=flat-square&logo=android&logoColor=white)
![Web](https://img.shields.io/badge/Web-4285F4?style=flat-square&logo=googlechrome&logoColor=white)

<img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
<img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white">
<img src="https://img.shields.io/badge/GBFS-FF6F00?style=flat-square">
<img src="https://img.shields.io/badge/Flutter-02569B?style=flat-square&logo=flutter&logoColor=white">

<br>

</div>

---

## Table of Contents

- [Project Introduction](#project-introduction)
- [AI Project Overview](#ai-project-overview)
- [Problem Statement and Motivation](#problem-statement-and-motivation)
- [Formal Problem Formulation](#formal-problem-formulation)
- [AI Algorithm: Greedy Best-First Search](#ai-algorithm-greedy-best-first-search)
- [Comparison Baseline: Breadth-First Search](#comparison-baseline-breadth-first-search)
- [AI Feature 1: Personalized Recommendations](#ai-feature-1-personalized-recommendations)
- [AI Feature 2: Similar Item Finder](#ai-feature-2-similar-item-finder)
- [Graph Construction and Preprocessing](#graph-construction-and-preprocessing)
- [AI Recommendation Workflow](#ai-recommendation-workflow)
- [System Architecture and AI Integration](#system-architecture-and-ai-integration)
- [Technical Implementation](#technical-implementation)
- [API Integration and Callable Mechanism](#api-integration-and-callable-mechanism)
- [How to Run the AI System](#how-to-run-the-ai-system)
- [Testing and Verification](#testing-and-verification)
- [Evaluation Methodology](#evaluation-methodology)
- [Experimental Results: GBFS vs BFS](#experimental-results-gbfs-vs-bfs)
- [Evaluation Limitations](#evaluation-limitations)
- [Future Improvements](#future-improvements)
- [References](#references)
- [About the Original PASA Application](#about-the-original-pasa-application)

---

## Project Introduction

PASA is a student-to-student marketplace for textbooks, uniforms, lab gowns, calculators, and drafting tools. Students can buy, swap, or get items for free from classmates.

As the number of marketplace listings grows, discovering relevant items becomes challenging. PASA-AI addresses this by integrating graph-based recommendation capabilities into the existing Flutter application.

PASA-AI implements two AI-powered features:

1. **Personalized Recommendations** – Suggests items on the home screen based on user search queries, interests, and viewing history
2. **Similar Item Finder** – Displays related items when viewing a listing details page

Both features use Greedy Best-First Search (GBFS), a classical AI search algorithm that explores a graph of marketplace listings using heuristic guidance to find relevant items.

---

## AI Project Overview

| Component | Description |
|-----------|-------------|
| **AI Algorithm** | Greedy Best-First Search (GBFS) |
| **Comparison Baseline** | Breadth-First Search (BFS) |
| **AI Approach** | Classical Graph Search |
| **Application** | Content-Based Item Recommendation |
| **Backend** | Python and FastAPI |
| **Frontend** | Flutter and Dart |
| **Marketplace Data** | PASA Listing Attributes |
| **Recommendation Features** | Personalized Recommendations and Similar Item Finder |

---

## Problem Statement and Motivation

### The Recommendation Problem in PASA

In a student marketplace, students search for school supplies using varied terminology. A student searching for "engineering textbook" may be interested in items described as "calculus book," "math reference," or "engineering reference manual." Traditional keyword-based matching fails to identify these conceptually related listings when the exact words do not overlap.

The existing PASA implementation relies on:
- Category filtering (Textbooks, Uniforms, Lab gowns, Calculators, Drafting tools, Others)
- Course and year level matching
- Basic title search

These approaches do not consider the semantic content of item descriptions or user interests. As the number of listings increases, students may struggle to discover items that match their needs through simple filtering alone.

### Why Graph-Based Search

Graph-based search is appropriate for PASA because:
- Item descriptions contain rich textual information about the items
- User search queries and interests provide explicit signals about what users are looking for
- No collaborative filtering data (user-item interaction history) is available
- The domain is well-suited to exploring relationships between similar items
- Classical AI search provides a principled approach to item traversal

### Why Heuristic-Guided Exploration

Heuristic guidance enables the system to:
- Prioritize listings that match user keywords, categories, courses, and years
- Explore the graph efficiently by following high-heuristic paths first
- Adapt to user interests expressed in natural language
- Balance exploration breadth with relevance focus

PASA-AI addresses the discovery problem by implementing heuristic-guided graph search using Greedy Best-First Search.

---

## Formal Problem Formulation

The recommendation task is formulated as a graph-search problem.

### State

A state represents a marketplace listing that is eligible for recommendation. Each listing has the following attributes:

- **id**: Unique identifier for the listing
- **title**: Listing title (e.g., "Calculus textbook (Stewart)")
- **description**: Detailed description of the item
- **category**: Item category (Textbooks, Calculators, Drafting tools, Lab gowns, Uniforms, School supplies)
- **course**: Target course (BSCS, BSIT, BSCE, BSEE, BSME, BSA, BSBA, "all courses")
- **year**: Academic year (1st year, 2nd year, 3rd year, 4th year)
- **condition**: Item condition (Brand new, Like new, Good, Fair)
- **owner_name**: Name of the seller
- **owner_id**: Unique identifier for the seller
- **type**: Listing type (SELL, SWAP, FREE)
- **price**: Asking price for the item
- **worth**: Estimated worth of the item
- **swap_for**: For SWAP listings, what the seller is looking for
- **mine**: Boolean indicating if the item belongs to the current user
- **status**: Item status (ACTIVE, GIVEN, SWAPPED, SOLD)

### Initial State

The initial search frontier is constructed from selected recommendation seeds. Seeds are selected using the following logic:

1. **Primary seeds**: Items with keyword score >= 0.75 (high keyword overlap with user query)
2. **Fill seeds**: Items with positive keyword scores below 0.75
3. **Attribute matches**: If insufficient keyword-based seeds, select items matching target category, course, or year

Seeds are sorted by keyword score (descending) and item ID (ascending) for deterministic behavior.

### Actions

An action consists of expanding a listing and exploring its eligible neighboring listings in the graph. When a listing is expanded, all adjacent listings in the graph are added to the frontier.

### Transition Model

The graph connects listings using the following edge rule:

**Edge exists between two listings if:**
- Same normalized category AND (Jaccard similarity >= 0.3 OR same normalized course OR same normalized year)

**Text normalization:**
- Convert to lowercase
- Replace non-alphanumeric characters with spaces
- Split on whitespace
- Filter to tokens with length >= 3
- Remove duplicates (convert to set)

**Attribute normalization:**
- Category: Convert to lowercase, apply alias mapping (e.g., "textbook" → "textbooks")
- Course: Convert to lowercase
- Year: Case-sensitive (e.g., "1st year" preserved)

**Jaccard similarity:**
```
Jaccard(A, B) = |A ∩ B| / |A ∪ B|
```
where A and B are sets of normalized keywords from item titles and descriptions.

### Goal Test

A visited listing qualifies as a recommendation if it satisfies the relevance conditions.

**Personalized Recommendations relevance:**
A listing is relevant if ANY of the following is true:
- Keyword score > 0 (any keyword overlap with user query)
- Category matches target category
- Course matches target course
- Year matches target year

**Similar Item Finder relevance:**
A listing is relevant if ANY of the following is true:
- Keyword score > 0 (any keyword overlap with reference item)
- Course matches reference item course
- Year matches reference item year

### Constraints

The following constraints are applied during search:

- **Active items only**: Only items with status ACTIVE are eligible
- **User-owned item exclusion**: Items owned by the current user are excluded
- **Reference item exclusion**: For Similar Item Finder, the reference item is excluded
- **Preferred listing type**: When specified, only items matching the preferred type (SELL, SWAP, FREE) are eligible
- **Same-category restriction**: Similar Item Finder only considers items in the same category as the reference item
- **Top-K limit**: The search stops when K recommendations are found or the frontier is exhausted

### Path Cost and Search Objective

This is a relevance-oriented graph search, not a shortest-path problem. The objective is to find K relevant listings that match the user's query or reference item. There is no cumulative path cost function. Each listing is evaluated independently based on its heuristic score and relevance conditions.

### Heuristic Function

The heuristic estimates the relevance of a listing to the user's query or reference item.

**Personalized Recommendations heuristic:**
```
h(n) = 0.6 × keyword_score + 0.2 × category_score + 0.1 × course_score + 0.1 × year_score
```

Where:
- **keyword_score** = |target_keywords ∩ item_keywords| / |target_keywords|
- **category_score** = 1.0 if item category matches target category, else 0.0
- **course_score** = 1.0 if item course matches target course, else 0.0
- **year_score** = 1.0 if item year matches target year, else 0.0

**Similar Item Finder heuristic:**
```
h(n) = 0.6 × keyword_score + 0.2 × course_score + 0.2 × year_score
```

Where:
- **keyword_score** = |reference_keywords ∩ item_keywords| / |reference_keywords|
- **course_score** = 1.0 if item course matches reference course, else 0.0
- **year_score** = 1.0 if item year matches reference year, else 0.0

The heuristic guides frontier ordering by prioritizing listings with higher heuristic scores. It estimates recommendation relevance, not distance to a goal state.

### What GBFS is Expected to Achieve

GBFS is expected to:
- Find K relevant listings that match the user's query or reference item
- Prioritize listings with higher heuristic scores (keyword overlap, category/course/year matches)
- Efficiently explore the graph by following high-heuristic paths first
- Handle disconnected components through component restart
- Return recommendations in order of heuristic-guided discovery

GBFS does not guarantee optimal recommendations. It makes locally optimal choices at each step by always expanding the frontier node with the highest heuristic score.

### Problem Formulation Diagram

```mermaid
flowchart LR
    subgraph Input["Input"]
        UQ[User Query / Reference Item]
        MI[Marketplace Items]
    end

    subgraph Preprocessing["Preprocessing"]
        HC[Hard Constraints<br/>Status, User-Owned, Type]
        SS[Seed Selection<br/>Keyword >= 0.75, Fill, Attribute Matches]
        GC[Graph Construction<br/>Jaccard >= 0.3 Edge Rule]
    end

    subgraph Search["GBFS Search"]
        PQ[Priority Queue<br/>Ordered by Heuristic]
        VS[Visited Set]
        GL[Goal List<br/>Top-K Recommendations]
    end

    subgraph Output["Output"]
        RR[Ranked Recommendations]
    end

    UQ --> HC
    MI --> HC
    HC --> SS
    SS --> GC
    GC --> PQ
    PQ --> VS
    PQ --> GL
    VS --> PQ
    GL --> PQ
    GL --> RR

    style Input fill:#e1f5ff
    style Preprocessing fill:#fff4e1
    style Search fill:#e8f5e9
    style Output fill:#f3e5f5
```

---

## AI Algorithm: Greedy Best-First Search

Greedy Best-First Search (GBFS) is a classical AI search algorithm that explores a graph by always expanding the frontier node with the highest heuristic score.

### How GBFS Works

1. **Initialization**: Create a priority queue and add virtual state with infinite heuristic
2. **Seed addition**: Add selected seed nodes to the priority queue with their heuristic scores
3. **Main loop**: While frontier not empty and fewer than K goals found:
   - Pop the node with highest heuristic score from the priority queue
   - Skip if already visited
   - Add to visited set
   - If the node is a listing (not virtual state), check relevance
   - If relevant and not already in goal list, add to goal list
   - Expand: Add all unvisited neighbors to the priority queue with their heuristic scores
4. **Component restart**: If frontier exhausted and fewer than K goals found, select the lowest-ID unvisited item as new component root and repeat
5. **Termination**: Return goal list when K goals found or no more nodes to explore

### Priority Queue Operation

GBFS uses a max-heap (implemented with negative values in Python's heapq) to always select the frontier node with the highest heuristic score. Each queue entry is a tuple:

```
(-heuristic_score, -keyword_score, item_id, item)
```

### Deterministic Tie-Breaking

When two nodes have the same heuristic score, GBFS breaks ties using:
1. Higher keyword score
2. Lower item ID (lexicographic)

This ensures deterministic behavior across runs.

### Visited Node Handling

A visited set tracks item IDs that have already been expanded. When a node is popped from the queue:
- If already visited, skip expansion (duplicate queue entry)
- If not visited, add to visited set and expand

This prevents infinite loops and redundant work.

### Disconnected Components

The marketplace graph may have disconnected components (groups of items not connected by edges). GBFS handles this through component restart:
- When the frontier is exhausted, select the lowest-ID unvisited item
- Restart search from this new component root
- Repeat until K goals found or no more items remain

### Recommendations Collection

Relevant listings are collected in a goal list as they are discovered. The search terminates when K recommendations are found or the graph is fully explored.

### Top-K Application

The search stops when K recommendations are found. If fewer than K relevant items exist in the graph, the search returns all available relevant items.

### Pseudocode

```
function GBFS(items, query, top_k):
    # Preprocessing
    eligible_items = apply_hard_constraints(items, user_id, preferred_type)
    seeds = select_seeds(eligible_items, query)
    adjacency, graph_stats = build_graph(eligible_items)

    # Search
    priority_queue = max_heap()
    visited = empty_set()
    goal_list = empty_list()

    # Add seeds to queue
    for seed in seeds:
        h = calculate_heuristic(seed, query)
        push(priority_queue, (-h, -keyword_score, seed.id, seed))

    # Main loop
    while priority_queue not empty and len(goal_list) < top_k:
        (-h, -keyword_score, item_id, item) = pop(priority_queue)

        if item_id in visited:
            continue
        visited.add(item_id)

        if is_relevant(item, query):
            if item.id not in goal_list:
                add(goal_list, item)

        # Expand neighbors
        for neighbor in adjacency[item.id]:
            if neighbor.id not in visited:
                h_neighbor = neighbor.heuristic_score
                push(priority_queue, (-h_neighbor, ...))

    # Component restart if needed
    while len(goal_list) < top_k:
        unvisited = [item for item in eligible_items if item.id not in visited]
        if not unvisited:
            break
        new_root = min(unvisited, key=lambda x: x.id)
        # Restart search from new_root

    return goal_list
```

### Worked Example: Priority Queue Selection

Consider a simplified example with three candidate items and the query "calculus textbook":

**Item A**: "Calculus textbook (Stewart)"
- Keywords: {"calculus", "textbook", "stewart"}
- Category: "textbooks"
- Course: "BSCS"
- Year: "1st year"

**Item B**: "Math reference book"
- Keywords: {"math", "reference", "book"}
- Category: "textbooks"
- Course: "BSCS"
- Year: "2nd year"

**Item C**: "Engineering drawing tools"
- Keywords: {"engineering", "drawing", "tools"}
- Category: "drafting tools"
- Course: "BSCE"
- Year: "2nd year"

**Target keywords**: {"calculus", "textbook"}

**Heuristic calculation for Personalized Recommendations** (target category = "textbooks", target course = "BSCS", target year = "1st year"):

- **Item A**: h = 0.6 × (2/2) + 0.2 × 1.0 + 0.1 × 1.0 + 0.1 × 1.0 = 0.6 + 0.2 + 0.1 + 0.1 = 1.0
- **Item B**: h = 0.6 × (0/2) + 0.2 × 1.0 + 0.1 × 1.0 + 0.1 × 0.0 = 0.0 + 0.2 + 0.1 + 0.0 = 0.3
- **Item C**: h = 0.6 × (0/2) + 0.2 × 0.0 + 0.1 × 0.0 + 0.1 × 0.0 = 0.0 + 0.0 + 0.0 + 0.0 = 0.0

**Priority queue entries** (using negative values for max-heap):
- Item A: (-1.0, -1.0, "item_a", Item A)
- Item B: (-0.3, -0.0, "item_b", Item B)
- Item C: (-0.0, -0.0, "item_c", Item C)

**Selection order**:
1. Pop Item A (highest heuristic: 1.0)
2. Pop Item B (next highest: 0.3)
3. Pop Item C (lowest: 0.0)

GBFS prioritizes Item A first because it has the highest heuristic score (perfect keyword match plus category/course/year matches). This demonstrates how GBFS uses heuristic guidance to explore the most promising nodes first.

### GBFS Search Process Diagram

```mermaid
flowchart TD
    Start([Start GBFS Search]) --> Init[Initialize Priority Queue<br/>and Visited Set]
    Init --> AddSeeds[Add Seeds to Priority Queue<br/>with Heuristic Scores]

    AddSeeds --> CheckFrontier{Frontier Empty<br/>OR Top-K Reached?}
    CheckFrontier -->|Yes| Return([Return Goal List])
    CheckFrontier -->|No| PopNode[Pop Highest-Heuristic Node]

    PopNode --> CheckVisited{Node Visited?}
    CheckVisited -->|Yes| CheckFrontier
    CheckVisited -->|No| MarkVisited[Mark as Visited]

    MarkVisited --> CheckRelevance{Node Relevant?}
    CheckRelevance -->|Yes| AddGoal[Add to Goal List]
    CheckRelevance -->|No| Expand
    AddGoal --> Expand[Expand Unvisited Neighbors<br/>Add to Priority Queue]

    Expand --> CheckFrontier

    CheckFrontier -->|Frontier Empty<br/>AND < Top-K| ComponentRestart{Unvisited Items?}
    ComponentRestart -->|Yes| SelectRoot[Select Lowest-ID<br/>Unvisited Item]
    ComponentRestart -->|No| Return
    SelectRoot --> AddSeeds

    style Start fill:#c8e6c9
    style Return fill:#ffcdd2
    style CheckFrontier fill:#fff9c4
    style CheckVisited fill:#fff9c4
    style CheckRelevance fill:#fff9c4
    style ComponentRestart fill:#fff9c4
```

**Note:** BFS uses a FIFO queue instead of a priority queue for frontier ordering. The only difference between GBFS and BFS is the frontier selection strategy (heuristic-guided vs breadth-first).

### Why GBFS for PASA

GBFS was selected for PASA because:
- It provides heuristic-guided exploration, prioritizing relevant items
- It balances exploration breadth with relevance focus
- It is a well-understood classical AI algorithm
- It can be directly compared against BFS as a baseline

GBFS does not guarantee optimal recommendations. It is a greedy algorithm that makes locally optimal choices at each step. Note that GBFS has higher measured runtime than BFS due to priority queue overhead (O(log n) vs O(1) for FIFO queue).

---

## Comparison Baseline: Breadth-First Search

Breadth-First Search (BFS) serves as the comparison baseline for GBFS.

### How BFS Differs

BFS uses a FIFO queue instead of a priority queue:
- GBFS: Priority queue (max-heap) ordered by heuristic score
- BFS: FIFO queue (deque) ordered by insertion time

### Identical Components

Both algorithms use the same:
- Catalog of eligible items
- Query inputs
- Hard constraints (active items, user-owned exclusion, preferred type)
- Seed selection logic
- Graph construction (same Jaccard threshold, same edge rules)
- Relevance checking conditions
- Top-K limit
- Component restart policy (lowest-ID unvisited item)

### Experimental Difference

The only difference between GBFS and BFS is frontier ordering:
- GBFS prioritizes frontier nodes using heuristic scores
- BFS explores using FIFO order (breadth-first)

This allows a fair comparison of whether heuristic guidance improves recommendation quality.

BFS is not a production AI feature. It is used only as an evaluation baseline to measure the value of heuristic guidance.

---

## AI Feature 1: Personalized Recommendations

**Location:** Home Screen → "Recommended for You" section

### Feature Purpose

The Personalized Recommendations feature suggests items to users based on their current search activity, interests, and viewing history. It helps students discover relevant items without requiring explicit searches.

### Input Signals

Flutter sends the following signals to the backend:

- **user_interest**: The user's current search query (e.g., "calculus textbook")
- **search_history**: Previous search queries aggregated as text
- **viewed_items**: Titles and descriptions of recently viewed items
- **user_id**: User identifier to exclude their own items
- **user_course**: User's course (e.g., "BSCS")
- **user_year**: User's year level (e.g., "2nd year")
- **preferred_type**: Preferred listing type (sell, swap, free)
- **top_k**: Number of recommendations to return (default 10)
- **marketplace_items**: Current marketplace listings

### Target Extraction

The backend extracts target information from the input:
- **target_keywords**: Normalized tokens from user_interest, search_history, and viewed_items
- **target_category**: Extracted from keywords using category aliases
- **target_course**: Normalized user_course
- **target_year**: user_year (case-sensitive)

### Eligibility Filtering

The recommender applies hard constraints to identify eligible listings:
- **Status filter**: Only ACTIVE items
- **User-owned filter**: Exclude items where owner_id matches user_id
- **Type filter**: If preferred_type specified, only matching types
- **Reference item filter**: Not applicable for personalized recommendations

### Seed Selection

Seeds are selected from eligible items using:
1. **Primary seeds**: Items with keyword_score >= 0.75 (threshold parameter, default 0.75)
2. **Fill seeds**: Items with 0 < keyword_score < 0.75
3. **Attribute matches**: If insufficient seeds (max 3 seeds), items matching category, course, or year

Seeds are sorted by keyword score (descending) and item ID (ascending).

### Graph Construction

The graph is built from eligible items using the edge rule:
- Same normalized category AND (Jaccard >= 0.3 OR same course OR same year)

### GBFS Traversal

GBFS explores the graph starting from seeds:
- Priority queue ordered by heuristic score
- Heuristic: h = 0.6 × keyword_score + 0.2 × category_score + 0.1 × course_score + 0.1 × year_score
- Visited set prevents redundant expansion
- Component restart from lowest-ID unvisited item if frontier exhausted

### Relevance Checking

A listing is relevant if:
- keyword_score > 0 OR category matches OR course matches OR year matches

### Ranking and Return

Relevant listings are collected in order of discovery. The similarity_score field in the response contains the heuristic score. Recommendations are returned as a JSON array with item_id, rank, similarity_score, and recommendation_type.

---

## AI Feature 2: Similar Item Finder

**Location:** Listing Details → "Similar Items" section

### Feature Purpose

The Similar Item Finder helps users discover alternatives to an item they are currently viewing. When a user opens a listing details page, the system displays other items that are related to the current listing.

### Reference Item Selection

The currently viewed listing serves as the reference item. Flutter sends the reference_item_id to the backend.

### Same-Category Restriction

Similar Item Finder only considers items in the same category as the reference item. This is enforced by the hard constraints during eligibility filtering.

### Reference Item Exclusion

The reference item is excluded from its own results.

### Candidate Eligibility

The recommender applies hard constraints:
- **Status filter**: Only ACTIVE items
- **User-owned filter**: Exclude items where owner_id matches user_id
- **Reference item filter**: Exclude the reference_item_id
- **Category filter**: Only items in the same category as reference item

### Seed Selection

Seeds are selected from same-category eligible items using:
1. **Primary seeds**: Items with keyword_score >= 0.75 relative to reference item
2. **Fill seeds**: Items with positive keyword scores
3. **Attribute matches**: Items matching reference course or year

### Graph Construction

The graph is built from same-category eligible items using the same edge rule as personalized recommendations.

### GBFS Traversal

GBFS explores the graph starting from seeds:
- Priority queue ordered by heuristic score
- Heuristic: h = 0.6 × keyword_score + 0.2 × course_score + 0.2 × year_score
- Same traversal logic as personalized recommendations

### Heuristic Ranking

The heuristic for Similar Item Finder uses keyword score relative to the reference item, plus course and year matching. Category is not included because all candidates are in the same category.

### Returned Similar Listings

Relevant listings are collected in order of discovery. The similarity_score field contains the heuristic score. Recommendations are returned as a JSON array with the same structure as personalized recommendations.

### Differences from Personalized Recommendations

- **Input**: Reference item ID instead of user query
- **Category restriction**: Only same-category items are considered
- **Heuristic**: No category component (already filtered by category)
- **Use case**: Discovery of alternatives vs personalized discovery

---

## Graph Construction and Preprocessing

The recommendation system includes several preprocessing components that prepare data for graph search.

### TextNormalizer

Normalizes text and extracts tokens:
- Convert to lowercase
- Replace non-alphanumeric characters with spaces
- Split on whitespace
- Filter to tokens with length >= 3
- Remove duplicates (convert to set)

### AttributeNormalizer

Normalizes item attributes:
- **Category**: Lowercase, apply alias mapping (e.g., "textbook" → "textbooks")
- **Course**: Lowercase
- **Year**: Case-sensitive (preserves "1st year", "2nd year")

### SeedSelector

Selects starting nodes for graph search:
- **Primary seeds**: High keyword overlap (score >= 0.75)
- **Fill seeds**: Positive keyword overlap below threshold
- **Attribute matches**: Category, course, or year matches as fallback
- Sorted by keyword score and item ID for determinism

### GraphBuilder

Constructs the item graph:
- **Edge rule**: Same category AND (Jaccard >= 0.3 OR same course OR same year)
- **Jaccard threshold**: 0.3
- **Undirected graph**: Edges are bidirectional
- **Adjacency list**: Dictionary mapping item IDs to neighbor lists
- **Graph statistics**: Node count, edge count, average degree, max degree, density, connected components

### HeuristicCalculator

Computes heuristic scores for frontier ordering:
- **Keyword score**: Overlap between target keywords and item keywords
- **Personalized heuristic**: 0.6 × keyword + 0.2 × category + 0.1 × course + 0.1 × year
- **Similar heuristic**: 0.6 × keyword + 0.2 × course + 0.2 × year

### RelevanceChecker

Determines if a listing qualifies as a recommendation:
- **Personalized relevance**: keyword > 0 OR category match OR course match OR year match
- **Similar relevance**: keyword > 0 OR course match OR year match

### GBFSRecommender

Implements Greedy Best-First Search:
- **recommend()**: Personalized recommendations
- **recommend_similar_to_item()**: Similar item recommendations
- **_gbfs_search()**: Core GBFS algorithm with priority queue
- Tracks search statistics: preprocessing time, search time, nodes generated, nodes popped, unique nodes visited, component restarts

### BFSRecommender

Implements Breadth-First Search (baseline):
- **recommend()**: Personalized recommendations using BFS
- **_bfs_search()**: Core BFS algorithm with FIFO queue
- Same graph, seeds, constraints, and relevance as GBFS
- Only difference: frontier ordering (FIFO vs priority queue)

### Preprocessing Clarification

Preprocessing evaluates all eligible items and constructs the graph before search traversal. GBFS does not avoid evaluating all candidates during preprocessing. The graph is built from all eligible items, and then GBFS explores this graph heuristically.

---

## AI Recommendation Workflow

### Personalized Recommendations Workflow

```mermaid
flowchart TD
    Start([User Activity]) --> Collect[Flutter Collects User Signals<br/>Search Query, History, Viewed Items]
    Collect --> Send[Flutter Sends HTTP POST<br/>to /recommend Endpoint]
    Send --> Normalize[Backend Normalizes Input<br/>Extract Keywords, Category, Course, Year]
    Normalize --> Filter[Apply Hard Constraints<br/>Status, User-Owned, Type]
    Filter --> Seeds[Select Initial Seeds<br/>Keyword Score >= 0.75<br/>Fill Seeds, Attribute Matches]
    Seeds --> Build[Build Listing Graph<br/>Jaccard Threshold 0.3<br/>Edge Rule: Same Category AND<br/>Jaccard >= 0.3 OR Same Course/Year]
    Build --> CalcHeuristic[Calculate Heuristic Scores<br/>0.6×keyword + 0.2×category + 0.1×course + 0.1×year]
    CalcHeuristic --> Insert[Insert Seeds into<br/>GBFS Priority Queue]
    Insert --> Pop{Top-K Reached?}
    Pop -->|Yes| ReturnJSON[Return JSON Response<br/>item_id, rank, similarity_score]
    Pop -->|No| PopNode[Pop Highest-Priority Node]
    PopNode --> CheckVisited{Node Visited?}
    CheckVisited -->|Yes| Pop
    CheckVisited -->|No| MarkVisited[Mark as Visited]
    MarkVisited --> CheckRelevance{Node Relevant?<br/>keyword > 0 OR<br/>Category/Course/Year Match}
    CheckRelevance -->|Yes| Collect[Collect Relevant Listing]
    CheckRelevance -->|No| Expand
    Collect --> Expand[Expand Unvisited Neighbors<br/>Add to Priority Queue]
    Expand --> CheckComponent{Frontier Empty<br/>AND < Top-K?}
    CheckComponent -->|Yes| ComponentRestart[Component Restart<br/>Select Lowest-ID Unvisited Item]
    CheckComponent -->|No| Pop
    ComponentRestart --> Insert
    ReturnJSON --> Display[Flutter Displays Recommendations<br/>Home Screen Section]

    style Start fill:#c8e6c9
    style ReturnJSON fill:#ffcdd2
    style Display fill:#c8e6c9
    style Pop fill:#fff9c4
    style CheckVisited fill:#fff9c4
    style CheckRelevance fill:#fff9c4
    style CheckComponent fill:#fff9c4
```

### Similar Item Finder Workflow

```mermaid
flowchart TD
    Start([User Opens Listing]) --> Send[Flutter Sends HTTP POST<br/>to /similar-items Endpoint<br/>with reference_item_id]
    Send --> FindRef[Backend Finds Reference Listing<br/>in Marketplace Items]
    FindRef --> ExtractRef[Extract Reference Keywords<br/>and Attributes]
    ExtractRef --> FilterStatus[Filter by Active Status]
    FilterStatus --> ExcludeOwn[Exclude User's Own Listings]
    ExcludeOwn --> ExcludeRef[Exclude Reference Listing]
    ExcludeRef --> CategoryRestrict[Apply Same-Category Restriction]
    CategoryRestrict --> SelectSeeds[Select Seeds<br/>Keyword Score >= 0.75<br/>Relative to Reference]
    SelectSeeds --> BuildGraph[Build Graph from<br/>Same-Category Items]
    BuildGraph --> CalcHeuristic[Calculate Similar-Item Heuristic<br/>0.6×keyword + 0.2×course + 0.2×year]
    CalcHeuristic --> Insert[Insert Seeds into<br/>GBFS Priority Queue]
    Insert --> Pop{Top-K Reached?}
    Pop -->|Yes| ReturnJSON[Return JSON Response<br/>Similar Items]
    Pop -->|No| PopNode[Pop Highest-Priority Node]
    PopNode --> CheckVisited{Node Visited?}
    CheckVisited -->|Yes| Pop
    CheckVisited -->|No| MarkVisited[Mark as Visited]
    MarkVisited --> CheckRelevance{Node Relevant?<br/>keyword > 0 OR<br/>Course/Year Match}
    CheckRelevance -->|Yes| Collect[Collect Relevant Candidate]
    CheckRelevance -->|No| Expand
    Collect --> Expand[Expand Unvisited Neighbors<br/>Add to Priority Queue]
    Expand --> CheckComponent{Frontier Empty<br/>AND < Top-K?}
    CheckComponent -->|Yes| ComponentRestart[Component Restart<br/>Select Lowest-ID Unvisited Item]
    CheckComponent -->|No| Pop
    ComponentRestart --> Insert
    ReturnJSON --> Display[Flutter Displays Similar Items<br/>Listing Details Section]

    style Start fill:#c8e6c9
    style ReturnJSON fill:#ffcdd2
    style Display fill:#c8e6c9
    style Pop fill:#fff9c4
    style CheckVisited fill:#fff9c4
    style CheckRelevance fill:#fff9c4
    style CheckComponent fill:#fff9c4
```

---

## System Architecture and AI Integration

### Architecture Overview

PASA-AI integrates an AI backend into the existing Flutter PASA application. The AI backend is a separate Python FastAPI service that handles recommendation logic, while Flutter handles the user interface and marketplace operations.

```mermaid
flowchart TB
    subgraph Flutter["Flutter PASA Application"]
        UI[User Interface]
        RS[Recommendation Service]
        MS[Marketplace Services]
        HS[Home Screen<br/>Personalized Recommendations]
        LD[Listing Details<br/>Similar Item Finder]
    end

    subgraph Backend["AI Backend (Python FastAPI)"]
        API[FastAPI API<br/>POST /recommend<br/>POST /similar-items]
        GBFS[GBFS Recommender]
        GB[Graph Builder]
        HC[Heuristic Calculator]
        RC[Relevance Checker]
    end

    UI --> MS
    UI --> RS
    HS --> RS
    LD --> RS
    RS -->|HTTP JSON| API
    API --> GBFS
    GBFS --> GB
    GBFS --> HC
    GBFS --> RC
    GBFS -->|JSON Response| API
    API --> RS
    RS --> UI
    RS --> HS
    RS --> LD

    style Flutter fill:#e1f5ff
    style Backend fill:#fff4e1
    style API fill:#ffcc80
    style GBFS fill:#ffcc80
```

### Component Responsibilities

**Flutter Application:**
- **User Interface**: Displays listings, search results, and recommendations
- **Recommendation Service**: Sends HTTP requests to the AI backend with user data and marketplace items
- **Marketplace Services**: Handles in-memory auth, listings, chat, and other marketplace operations

**AI Backend:**
- **FastAPI API**: Exposes HTTP endpoints for recommendation requests
- **GBFS Recommender**: Implements heuristic-guided graph search
- **Graph Builder**: Constructs item graph from marketplace listings
- **Heuristic Calculator**: Computes heuristic scores for frontier ordering
- **Relevance Checker**: Determines if listings qualify as recommendations

### Communication Protocol

Flutter communicates with the AI backend via HTTP POST requests with JSON payloads:

1. Flutter sends user data (interests, search history, viewed items) and marketplace items to the backend
2. The backend processes the request using GBFS graph search
3. The backend returns a JSON response with ranked recommendations
4. Flutter parses the response and displays the recommendations

### Why Separate Backend

The AI backend is separate from Flutter for several reasons:
- **Language**: GBFS and its dependencies are Python libraries, not available in Dart
- **Performance**: Python provides efficient graph traversal and heuristic computation
- **Modularity**: AI logic is independent of Flutter, allowing easier updates and testing
- **Resource Management**: The backend can be scaled independently if needed

---

## Technical Implementation

### Backend Implementation Files

**`ai_recommendation/gbfs_recommender.py`**
- Implements the GBFS and BFS recommendation algorithms
- Contains TextNormalizer, AttributeNormalizer, HeuristicCalculator, RelevanceChecker, SeedSelector, GraphBuilder
- Implements GBFSRecommender.recommend() for personalized recommendations
- Implements GBFSRecommender.recommend_similar_to_item() for similar item discovery
- Implements BFSRecommender.recommend() as baseline comparison
- Tracks search statistics (timing, nodes generated/popped/visited, component restarts, graph stats)

**`ai_recommendation/api.py`**
- FastAPI application exposing recommendation endpoints
- Defines Pydantic models for request/response validation
- Implements `/`, `/health`, `/recommend`, and `/similar-items` endpoints
- Configures CORS for Flutter communication
- Converts between API models and internal Item dataclass

**`ai_recommendation/data_loader.py`**
- Defines the Item dataclass representing marketplace items
- Defines ListingType (SELL, SWAP, FREE) and ItemStatus (ACTIVE, GIVEN, SWAPPED, SOLD) enums
- Implements load_sample_data() to load sample listings (8 items from seeded PASA data)
- Provides data structures used by the recommender

**`ai_recommendation/requirements.txt`**
- Lists Python dependencies:
  - `numpy>=1.24.0` for numerical operations
  - `fastapi>=0.104.0` for the web server
  - `uvicorn>=0.24.0` for ASGI server
  - `pydantic>=2.0.0` for data validation

**`ai_recommendation/evaluation_gbfs_bfs.py`**
- Original Phase 4 evaluation script comparing GBFS vs BFS
- Uses 30-item synthetic evaluation catalog with manual relevance judgments
- Calculates Precision@K, Recall@K, F1@K, NDCG@K, Hit Rate@K, Coverage

**`ai_recommendation/evaluation_rigorous.py`**
- Rigorous evaluation script with improved timing (time.perf_counter())
- Runs 30 repetitions per query for timing statistics
- Macro-averaging for aggregate metrics
- Produces query-level results table

**`ai_recommendation/evaluation_large_catalogs.py`**
- Evaluation script for larger synthetic catalogs (100, 500, 1000 items)
- Uses synthetic relevance judgments based on keyword matching
- Compares GBFS vs BFS across catalog sizes

**`ai_recommendation/synthetic_catalog_generator.py`**
- Generates synthetic catalogs at scale (100, 500, 1000 items)
- Uses realistic PASA categories, courses, years, and listing types
- Creates synthetic relevance judgments for evaluation

**`ai_recommendation/test_gbfs.py`**
- Unit tests for GBFS components (11 tests)
- Tests text normalization, attribute normalization, heuristic calculation, relevance checking, graph construction, seed selection, GBFS search, BFS search, hard constraints, similar items, empty cases

**`ai_recommendation/test_boundary_cases.py`**
- Boundary and no-solution test cases (5 tests)
- Tests no relevant items, all items relevant, single-item catalog, empty eligible items, no seeds

**`ai_recommendation/test_api.py`**
- Integration tests for FastAPI endpoints (11 tests)
- Tests successful recommendations, empty marketplace, inactive listing exclusion, own item exclusion, preferred type, zero similarity, similar items, invalid data, health check, root endpoint

**`ai_recommendation/test_evaluation_metrics.py`**
- Tests for evaluation metric calculations
- Verifies Precision@K, Recall@K, F1@K, NDCG@K calculations

### Flutter Integration Files

**`lib/services/recommendation_service.dart`**
- Implements RecommendationService class
- Communicates with the FastAPI backend via HTTP POST
- Converts Flutter Item objects to API format
- Parses API responses into Flutter Recommendation objects
- Implements getRecommendations() for personalized recommendations
- Implements getSimilarItems() for similar item discovery
- Configures API base URL (default: `http://localhost:8000`)

**Home Screen Integration**
- Located in `lib/features/home/`
- Calls RecommendationService.getRecommendations() when displaying the home screen
- Displays recommendations in the "Recommended for You" section

**Listing Details Integration**
- Located in `lib/features/listings/`
- Calls RecommendationService.getSimilarItems() when displaying item details
- Displays similar items in the "Similar Items" section

---

## API Integration and Callable Mechanism

### Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/` | API information and available endpoints |
| GET | `/health` | Backend health check |
| POST | `/recommend` | Generate personalized recommendations using GBFS |
| POST | `/similar-items` | Find items similar to a reference item using GBFS |

### Request Format: /recommend

The `/recommend` endpoint accepts a JSON payload with the following structure:

```json
{
  "user_interest": "calculus textbook",
  "search_history": "textbooks math",
  "viewed_items": "engineering book",
  "user_id": "user123",
  "user_course": "BSCS",
  "user_year": "2nd year",
  "preferred_type": "sell",
  "top_k": 10,
  "marketplace_items": [
    {
      "id": "item_001",
      "title": "Calculus textbook (Stewart)",
      "description": "Few highlights in chapters 1 to 3",
      "category": "Textbooks",
      "course": "BSCS",
      "year": "1st year",
      "condition": "Good",
      "owner_name": "Rjay",
      "owner_id": "u2",
      "type": "sell",
      "price": 350.0,
      "worth": 900.0,
      "swap_for": null,
      "mine": false,
      "status": "active"
    }
  ]
}
```

### Response Format: /recommend

The endpoint returns a JSON array of recommendations:

```json
[
  {
    "item_id": "item_001",
    "rank": 1,
    "similarity_score": 0.7,
    "recommendation_type": "heuristic_match"
  }
]
```

The `similarity_score` field contains the heuristic relevance score (range [0, 1]). The `recommendation_type` field is always "heuristic_match" for GBFS recommendations.

### Request Format: /similar-items

The `/similar-items` endpoint accepts:

```json
{
  "reference_item_id": "item_001",
  "user_id": "user123",
  "top_k": 5,
  "marketplace_items": [...]
}
```

### Response Format: /similar-items

Returns the same recommendation format as `/recommend`.

### Startup Command

Start the FastAPI server:

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

The API version is 2.0.0.

### Independent Usage

Another application or developer can call the recommendation mechanism independently of Flutter by sending HTTP POST requests to the `/recommend` or `/similar-items` endpoints with the appropriate JSON payloads. The API is self-contained and does not require Flutter.

---

## How to Run the AI System

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Flutter SDK installed and available on your `PATH`
- Dart SDK 3.14 or newer

### Backend Setup

1. **Navigate to the AI backend directory:**
   ```powershell
   cd ai_recommendation
   ```

2. **Install Python dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Start the FastAPI server:**
   ```powershell
   uvicorn api:app --host 0.0.0.0 --port 8000
   ```

### Flutter Setup

1. **Navigate to the project root:**
   ```powershell
   cd ..
   ```

2. **Install Flutter dependencies:**
   ```powershell
   flutter pub get
   ```

3. **Configure the API URL:**

   The Flutter recommendation service is configured in `lib/services/recommendation_service.dart`. The default local integration uses port 8000. To configure this, modify the `baseUrl` constant in the file or set it at runtime:

   ```dart
   static const String baseUrl = String.fromEnvironment(
     'RECOMMENDATION_API_URL',
     defaultValue: 'http://localhost:8000',
   );
   ```

4. **Run the Flutter application:**
   ```powershell
   flutter run -d chrome
   ```

   Or use another target from `flutter devices`.

### Verification

To verify the integration:
1. Start the FastAPI backend
2. Start the Flutter application
3. Navigate to the home screen and observe the "Recommended for You" section
4. Open a listing details page and observe the "Similar Items" section
5. Monitor the FastAPI backend logs for incoming API requests

---

## Testing and Verification

### Automated Backend Tests

The AI backend includes comprehensive automated tests:

```powershell
cd ai_recommendation
python test_gbfs.py
python test_boundary_cases.py
python test_api.py
```

**Test Results:**
- **GBFS tests (test_gbfs.py):** 11/11 passed
  - Text normalization
  - Attribute normalization
  - Heuristic calculation
  - Relevance checking
  - Graph construction
  - Seed selection
  - GBFS search
  - BFS search
  - Hard constraints
  - Similar items
  - Empty cases

- **Boundary tests (test_boundary_cases.py):** 5/5 passed
  - No relevant items
  - All items relevant
  - Single-item catalog
  - Empty eligible items
  - No seeds selected

- **API tests (test_api.py):** 11/11 passed
  - Successful recommendation requests
  - Empty marketplace handling
  - Inactive listing exclusion
  - User-owned item exclusion
  - Preferred listing type filtering
  - Zero similarity behavior
  - Similar items endpoint
  - Similar items empty category
  - Invalid request data validation
  - Health check and root endpoints

- **Total:** 27/27 tests passed

### Integration Verification

Flutter-to-backend integration was verified by monitoring backend logs during actual app usage:

- **`/recommend` requests:** Successful POST requests from Flutter
- **`/similar-items` requests:** Successful POST requests from Flutter
- **All requests:** Returned HTTP 200 OK
- **CORS:** Preflight (OPTIONS) requests handled successfully

This verification confirms that the Flutter application successfully communicates with the GBFS backend and that both recommendation features function correctly in an integrated environment.

### What the Tests Verify

The automated tests verify:
- Correct text and attribute normalization
- Accurate heuristic calculation with correct weights
- Proper relevance checking for both personalized and similar-item scenarios
- Correct graph construction with Jaccard threshold 0.3
- Seed selection with keyword and attribute fallbacks
- GBFS and BFS search execution
- Hard constraint filtering (status, user-owned, type)
- API request/response handling and validation
- Error handling for invalid inputs
- Boundary and no-solution cases

The integration verification verifies:
- Successful HTTP communication between Flutter and the FastAPI backend
- Correct endpoint routing and request formatting
- Real-time recommendation generation in the integrated system

---

## Evaluation Methodology

### Algorithms Compared

- **GBFS**: Greedy Best-First Search with heuristic-guided frontier ordering
- **BFS**: Breadth-First Search with FIFO frontier ordering (baseline)

### Evaluation Catalogs

Four catalog sizes were evaluated:

| Catalog Size | Description |
|--------------|-------------|
| 30 items | Original synthetic evaluation catalog with manual relevance judgments |
| 100 items | Synthetic catalog generated for scale testing |
| 500 items | Synthetic catalog generated for scale testing |
| 1,000 items | Synthetic catalog generated for scale testing |

The original 30-item catalog uses manual relevance judgments assigned by the project team. The larger catalogs (100, 500, 1000 items) use synthetic relevance judgments based on keyword matching/Jaccard similarity.

### Queries

Seven student-oriented queries were used for evaluation:

1. "calculus textbook"
2. "scientific calculator"
3. "drafting tools engineering drawing"
4. "laboratory gown lab coat"
5. "PE uniform physical education"
6. "computer science programming textbook"
7. "school supplies notebooks pens"

### Relevance Judgments

**Original 30-item evaluation:**
- Manual relevance judgments assigned by the project team
- Three-point scale: 0 = not relevant, 1 = partially relevant, 2 = highly relevant
- For Precision@5, Recall@5, F1@5: scores >= 1 are considered relevant (binary relevance)
- For NDCG@5: graded relevance (0, 1, 2) is used

**Larger synthetic catalogs:**
- Synthetic relevance judgments based on keyword matching/Jaccard similarity
- Jaccard overlap threshold: >= 0.5 for highly relevant (score 2), >= 0.2 for partially relevant (score 1)
- These are NOT real user preferences or real user interaction data
- Do not claim synthetic results represent real user satisfaction

### Fairness Conditions

Both algorithms use identical:
- Catalog (same items for each test)
- Query inputs (same query strings)
- Hard constraints (status, user-owned, preferred type)
- Seeds (same seed selection logic)
- Graph construction (same Jaccard threshold 0.3, same edge rules)
- Relevance checking (same relevance conditions)
- Top-K limit (same K value)
- Component restart policy (lowest-ID unvisited item)

**Only difference:** Frontier ordering (priority queue for GBFS, FIFO queue for BFS)

### Metrics

**Quality Metrics:**
- **Precision@5**: (relevant items in top 5) / 5
- **Recall@5**: (relevant items in top 5) / (total relevant items)
- **F1@5**: 2 × (Precision@5 × Recall@5) / (Precision@5 + Recall@5)
- **NDCG@5**: DCG@5 / IDCG@5 (using graded relevance)

**Performance Metrics:**
- **Preprocessing time**: Time for hard constraints, seed selection, graph construction
- **Search time**: Time for graph traversal only
- **Total time**: Preprocessing + Search time

**Search Statistics:**
- **Nodes generated**: Number of nodes added to frontier
- **Nodes popped**: Number of nodes removed from frontier
- **Unique nodes visited**: Number of unique nodes expanded
- **Component restarts**: Number of times search restarted from new component

**Timing Methodology:**
- Original 30-item evaluation: 30 repetitions per query using `time.perf_counter()`
- Reported as mean ± standard deviation
- Repeated measurements provide mean and standard deviation for execution time

---

## Experimental Results: GBFS vs BFS

### Original 30-Item Catalog

**Aggregate Quality Metrics:**

| Metric | GBFS | BFS |
|---|---:|---:|
| Precision@5 | 0.5429 | 0.6000 |
| Recall@5 | 0.6267 | 0.6650 |
| F1@5 | 0.5645 | 0.6103 |
| NDCG@5 | 0.7185 | 0.7311 |

**Runtime (30 repetitions, mean ± std):**

| Metric | GBFS | BFS |
|---|---:|---:|
| Preprocessing | 0.0006s ± 0.0002s | 0.0006s ± 0.0002s |
| Search | 0.0005s ± 0.0002s | 0.0002s ± 0.0001s |
| Total | 0.0011s ± 0.0003s | 0.0008s ± 0.0003s |

**Graph Statistics:**
- Node count: 30
- Edge count: 57
- Average degree: 3.80
- Maximum degree: 9
- Graph density: 0.1310
- Connected components: 6

**Interpretation:** BFS performed better on the original 30-item evaluation. This may be due to the small graph size and the component restart policy (lowest-ID unvisited item), which can reduce GBFS's heuristic advantage.

### Larger Synthetic Catalogs

**Quality Metrics by Catalog Size:**

| Catalog Size | GBFS P@5 | BFS P@5 | GBFS R@5 | BFS R@5 | GBFS F1@5 | BFS F1@5 | GBFS NDCG@5 | BFS NDCG@5 |
|---|---|---|---|---|---|---|---|---|
| 30 | 0.5429 | 0.6000 | 0.6267 | 0.6650 | 0.5645 | 0.6103 | 0.7185 | 0.7311 |
| 100 | 0.5143 | 0.5143 | 0.3786 | 0.3786 | 0.4286 | 0.4286 | 0.7179 | 0.7179 |
| 500 | 0.7143 | 0.4571 | 0.2261 | 0.0483 | 0.1941 | 0.0864 | 0.7560 | 0.4715 |
| 1000 | 0.8000 | 0.4571 | 0.1364 | 0.0240 | 0.1811 | 0.0453 | 0.7602 | 0.4715 |

![GBFS and BFS recommendation quality comparison](assets/evaluation/recommendation_quality.png)

**Figure:** Precision@5 and NDCG@5 comparison across catalog sizes. GBFS shows higher quality metrics at 500 and 1000 items, while BFS performs better at 30 items.

**Runtime by Catalog Size:**

| Catalog Size | GBFS Search | BFS Search | GBFS Total | BFS Total |
|---|---|---|---|---|
| 30 | 0.0005s | 0.0002s | 0.0011s | 0.0008s |
| 100 | 0.0052s | 0.0012s | 0.0068s | 0.0035s |
| 500 | 0.0257s | 0.0023s | 0.0640s | 0.0430s |
| 1000 | 0.1989s | 0.0131s | 0.4598s | 0.2708s |

![GBFS and BFS execution time comparison (logarithmic scale)](assets/evaluation/execution_time.png)

**Figure:** Total execution time comparison on logarithmic scale. BFS has lower measured runtime than GBFS at all catalog sizes due to FIFO queue overhead (O(1) vs O(log n) for priority queue).

**Graph Statistics by Catalog Size:**

| Catalog Size | Nodes | Edges | Average Degree | Density | Components |
|---|---|---|---|---|---|
| 30 | 30 | 57 | 3.80 | 0.1310 | 6 |
| 100 | 100 | 2716 | 54.32 | 0.5495 | 6 |
| 500 | 500 | 13608 | 54.43 | 0.1091 | 6 |
| 1000 | 1000 | 54307 | 108.61 | 0.1087 | 6 |

![Graph structure: nodes and edges across catalog sizes](assets/evaluation/graph_structure.png)

**Figure:** Graph structure shows increasing edge counts with catalog size. The 100-item catalog has substantially higher density (0.5495) compared to 500 and 1000-item catalogs (~0.109).

### Interpretation

- **30 items**: BFS performed better. Small graph size and component restarts may favor BFS.
- **100 items**: Tie. Transition point where heuristic guidance begins to show value.
- **500 items**: GBFS performed better on quality metrics. Heuristic guidance provides value in larger search spaces. Note that graph density differs from 30-item catalog (0.1091 vs 0.1310), which may also influence results.
- **1000 items**: GBFS significantly outperformed BFS in quality metrics (0.8000 vs 0.4571 Precision@5). Note that graph density (0.1087) is similar to 500-item catalog.
- **Runtime**: GBFS has higher measured search time than BFS at all scales (priority queue overhead), but total time remains sub-second even at 1000 items.
- **Synthetic relevance**: Larger-catalog results are based on synthetic keyword/Jaccard-based relevance judgments, not real user behavior.

GBFS's larger-catalog quality results are promising but do not establish real-world superiority or statistical significance. The results demonstrate that heuristic guidance provides value as the marketplace scales. Graph structure differences (density, connectivity) may also contribute to observed quality differences.

---

## Evaluation Limitations

**Synthetic evaluation catalogs:**
- The 30, 100, 500, and 1000-item catalogs are synthetic and do not represent actual marketplace listings.

**Synthetic relevance judgments:**
- Larger-catalog relevance judgments are based on keyword matching/Jaccard similarity
- These are NOT real user preferences or real user interaction data
- Do not claim synthetic results represent real user satisfaction

**Manual judgments on original catalog:**
- The 30-item evaluation uses manual relevance judgments assigned by the project team
- These judgments may involve subjective bias

**No real user behavior data:**
- No actual user interaction data (clicks, saves, purchases) was used
- User satisfaction with recommendations has not been measured

**No popularity baseline:**
- Independent popularity data is unavailable in the codebase
- No comparison against popularity-based recommendations was conducted

**Similar Item Finder not in larger experiments:**
- Larger-catalog experiments only evaluated Personalized Recommendations
- Similar Item Finder was not included in the 500 and 1000-item experiments

**No statistical significance testing:**
- No statistical significance tests were conducted for quality differences
- Results are descriptive, not inferential

**No real-world validation:**
- No validation with real PASA marketplace data at 500+ active listings
- Results are based on synthetic catalogs only

**Higher GBFS runtime:**
- GBFS has higher measured runtime compared with BFS in the reported experiments
- This is due to priority queue overhead (O(log n) vs O(1) for BFS)

---

## Future Improvements

**Heuristic-guided component restart:**
- Select unvisited item with highest heuristic score as new component root (instead of lowest-ID)
- This would address the primary weakness identified in the 30-item evaluation
- Implement as a separate experimental variant to test against current GBFS

**Adaptive Jaccard threshold:**
- Adapt Jaccard threshold based on graph density (lower for sparse graphs, higher for dense graphs)
- Would improve graph connectivity and reduce component restarts
- Apply to both GBFS and BFS (graph construction is shared)

**Beam Search:**
- Implement Beam Search variant that keeps top k nodes in frontier
- Provides balance between greedy exploration and breadth-first exploration
- Would create a new variant distinct from GBFS and BFS

**Adaptive heuristic weights:**
- Adapt heuristic weights based on query type (category-focused, course-focused, general)
- Would require query classification
- May improve quality for specific query types

**Early termination:**
- Terminate search when average heuristic of goal_list exceeds confidence threshold
- Would improve speed for high-confidence queries
- Trade-off between speed and completeness

**Real user feedback collection:**
- Collect user interaction data (clicks, saves, purchases)
- Measure recommendation quality using standard metrics
- Conduct A/B testing between GBFS and baseline approaches

**Popularity tracking:**
- Implement popularity tracking in the PASA database
- Enable popularity baseline comparison in future evaluations

**Separate evaluation of Similar Item Finder:**
- Evaluate Similar Item Finder using the same rigorous methodology
- Include Similar Item Finder in larger-catalog experiments

**Testing with real PASA marketplace data:**
- Test with real PASA marketplace data when the catalog reaches sufficient scale (500+ active listings)
- Validate synthetic results against real-world performance

These improvements are proposed but have NOT been implemented. They require further investigation and testing before adoption.

---

## References

### Academic References

1. **Russell, S., & Norvig, P.** (2020). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson. Chapter 3: Solving Problems by Searching.

2. **Hart, E., Nilsson, N. J., & Raphael, B.** (1968). A Formal Basis for the Heuristic Determination of Minimum Cost Paths. *IEEE Transactions on Systems Science and Cybernetics*, 4(2), 100-107. [DOI](https://doi.org/10.1109/TSSC.1968.300136)

3. **Pearl, J.** (1984). *Heuristics: Intelligent Search Strategies for Computer Problem Solving*. Addison-Wesley.

### Technical Documentation

4. **Python heapq Documentation.** (2024). https://docs.python.org/3/library/heapq.html

5. **FastAPI Documentation.** (2024). https://fastapi.tiangolo.com/

6. **Flutter Documentation.** (2024). https://flutter.dev/docs

7. **Pydantic Documentation.** (2024). https://docs.pydantic.dev/

### Graph Search and Recommendation Systems

8. **Aggarwal, C. C.** (2016). *Recommender Systems: The Textbook*. Springer.

9. **Ricci, F., Rokach, L., & Shapira, B.** (2011). Introduction to Recommender Systems Handbook. In *Recommender Systems Handbook* (pp. 1-35). Springer.

### PASA Project References

10. **PASA-AI Repository.** (2024). https://github.com/kelleeerrrr/PASA-AI

11. **PASA Original Application README.** (2024). See [APP_README.md](APP_README.md) for documentation of the original PASA marketplace application.

---

## About the Original PASA Application

PASA was originally developed as a student-to-student marketplace application for textbooks, uniforms, lab gowns, calculators, and drafting tools. The application includes features such as:

- User registration and authentication
- Searchable marketplace feed with category filtering
- Course-aware discovery (items matching the user's course and year appear first)
- Item details, messaging, and meetup scheduling
- Listing management (post, edit, mark as sold/swapped/given away)
- Saved items and profile summaries

PASA-AI extends the original PASA application by adding graph-based recommendation capabilities using Greedy Best-First Search. The original marketplace functionality remains intact, while the AI backend provides intelligent discovery features.

---

