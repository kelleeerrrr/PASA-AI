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
<img src="https://img.shields.io/badge/Sentence%20Transformers-FF6F00?style=flat-square&logo=huggingface&logoColor=white">
<img src="https://img.shields.io/badge/Flutter-02569B?style=flat-square&logo=flutter&logoColor=white">

<br>

</div>

---

## Table of Contents

- [Project Introduction](#project-introduction)
- [AI Project Overview](#ai-project-overview)
- [Problem Statement and Motivation](#problem-statement-and-motivation)
- [AI Algorithm: Sentence-BERT](#ai-algorithm-sentence-bert)
- [AI Feature 1: Personalized Recommendations](#ai-feature-1-personalized-recommendations)
- [AI Feature 2: Similar Item Finder](#ai-feature-2-similar-item-finder)
- [AI Recommendation Workflow](#ai-recommendation-workflow)
- [System Architecture and AI Integration](#system-architecture-and-ai-integration)
- [Technical Implementation](#technical-implementation)
- [API Integration](#api-integration)
- [How to Run the AI System](#how-to-run-the-ai-system)
- [Testing and Verification](#testing-and-verification)
- [Evaluation and Results](#evaluation-and-results)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [References](#references)
- [About the Original PASA Application](#about-the-original-pasa-application)

---

## Project Introduction

PASA is a student-to-student marketplace for textbooks, uniforms, lab gowns, calculators, and drafting tools. Students can buy, swap, or get items for free from classmates.

As the number of marketplace listings grows, discovering relevant items becomes challenging. PASA-AI addresses this by integrating semantic recommendation capabilities into the existing Flutter application.

PASA-AI implements two AI-powered features:

1. **Personalized Recommendations** – Suggests items on the home screen based on user search queries, interests, and viewing history
2. **Similar Item Finder** – Displays conceptually related items when viewing a listing details page

Both features use Sentence-BERT (SBERT), a pretrained transformer model that captures semantic relationships between text, enabling the system to understand item descriptions beyond simple keyword matching.

---

## AI Project Overview

| Component | Description |
|-----------|-------------|
| **AI Algorithm** | Sentence-BERT (SBERT) |
| **Similarity Method** | Cosine Similarity |
| **Pretrained Model** | sentence-transformers/all-MiniLM-L6-v2 |
| **AI Domain** | Natural Language Processing |
| **Application** | Content-Based Recommendation |
| **Embedding Dimension** | 384 |
| **Backend** | Python and FastAPI |
| **Frontend Integration** | Flutter and Dart |

Both recommendation features use the same SBERT model and cosine similarity approach. The model is pretrained and used directly without fine-tuning on PASA-specific data.

---

## Problem Statement and Motivation

### The Recommendation Problem in PASA

In a student marketplace, students search for school supplies using varied terminology. A student searching for "engineering textbook" may be interested in items described as "calculus book," "math reference," or "engineering reference manual." Traditional keyword-based matching fails to identify these conceptually related listings when the exact words do not overlap.

The existing PASA implementation relies on:
- Category filtering (Textbooks, Uniforms, Lab gowns, Calculators, Drafting tools, Others)
- Course and year level matching
- Basic title search

These approaches do not consider the semantic content of item descriptions or user interests. As the number of listings increases, students may struggle to discover items that match their needs through simple filtering alone.

### Why Content-Based Recommendation

Content-based recommendation is appropriate for PASA because:
- Item descriptions contain rich textual information about the items
- User search queries and interests provide explicit signals about what users are looking for
- No collaborative filtering data (user-item interaction history) is available
- The domain is well-suited to semantic understanding of school-related terminology

### Why Semantic Understanding

Semantic understanding enables the system to:
- Recognize that "calculus textbook" and "math book" are conceptually related
- Identify relevant items even when descriptions use different terminology
- Provide recommendations based on the meaning of text rather than exact word overlap
- Adapt to user interests expressed in natural language

PASA-AI addresses the discovery problem by implementing semantic similarity-based recommendations using Sentence-BERT.

---

## AI Algorithm: Sentence-BERT

### Background: BERT and Sentence-BERT

**BERT (Bidirectional Encoder Representations from Transformers)** is a transformer-based language model pretrained on large text corpora. It learns contextual representations of words by considering both left and right context simultaneously. However, BERT produces token-level embeddings, not sentence-level embeddings suitable for semantic similarity tasks.

**Sentence-BERT (SBERT)** extends BERT to produce sentence-level embeddings. It uses a siamese network architecture with shared BERT encoders and a pooling strategy to convert token-level outputs into fixed-dimensional sentence embeddings. SBERT is specifically designed for semantic similarity, semantic search, and clustering tasks.

### Why SBERT for Semantic Similarity

SBERT is suitable for PASA because:
- It produces dense vector representations (embeddings) that capture semantic meaning
- Cosine similarity between embeddings measures semantic relatedness efficiently
- It is pretrained on large corpora, requiring no PASA-specific training data
- The `all-MiniLM-L6-v2` model is optimized for speed while maintaining good accuracy
- It handles variable-length text inputs naturally

### Model Selection: all-MiniLM-L6-v2

The selected model is `sentence-transformers/all-MiniLM-L6-v2`, a compact SBERT model with the following characteristics:
- **Architecture:** MiniLM (a distilled version of BERT)
- **Layers:** 6 transformer layers
- **Hidden size:** 384
- **Embedding dimension:** 384
- **Parameters:** ~22 million
- **Training data:** Large-scale sentence pairs from various sources

This model was selected for its balance between accuracy and computational efficiency, making it suitable for real-time recommendation in a web application.

### Embedding Generation Process

For PASA-AI, the embedding generation process works as follows:

1. **Text Combination:** For each marketplace listing, the title and description are combined into a single text string:
   ```
   "{title}. {description}"
   ```

2. **SBERT Encoding:** The combined text is passed through the SBERT model:
   ```
   embedding = SBERT_model(text)
   ```
   The model outputs a 384-dimensional vector representing the semantic meaning of the listing.

3. **User Query Encoding:** User search queries, interests, search history, and viewed items are encoded using the same SBERT model:
   ```
   query_embedding = SBERT_model(user_query)
   interest_embedding = SBERT_model(user_interest)
   history_embedding = SBERT_model(search_history)
   viewed_embedding = SBERT_model(viewed_items)
   ```

### Cosine Similarity

Cosine similarity measures the cosine of the angle between two vectors. It is defined as:

```
cos(A, B) = (A · B) / (||A|| × ||B||)
```

Where:
- **A** and **B** are the embedding vectors
- **A · B** is the dot product of A and B
- **||A||** and **||B||** are the Euclidean norms (magnitudes) of A and B

A cosine similarity of 1 indicates identical direction (perfect similarity), 0 indicates orthogonality (no similarity), and -1 indicates opposite direction. For SBERT embeddings, typical meaningful similarity scores for related text range from 0.3 to 0.8.

### SBERT Workflow

```mermaid
flowchart LR
    A[Input Text] --> B[SBERT Model<br/>all-MiniLM-L6-v2]
    B --> C[384-Dimensional<br/>Embedding]
    C --> D[Cosine Similarity<br/>Computation]
    D --> E[Similarity Score]
    E --> F[Ranked Recommendations]
```

### Important Clarification

PASA-AI uses a **pretrained** SBERT model. We did not train SBERT from scratch or fine-tune it using a custom PASA dataset. The model is used as-is, leveraging its general semantic understanding capabilities trained on large-scale text corpora.

---

## AI Feature 1: Personalized Recommendations

**Location:** Home Screen → "Recommended for You" section

### Feature Purpose

The Personalized Recommendations feature suggests items to users based on their current search activity, interests, and viewing history. It helps students discover relevant items without requiring explicit searches.

### Recommendation Signals

The recommender combines multiple signals to generate personalized suggestions:

| Signal | Weight | Description |
|--------|--------|-------------|
| **Current search query** | 1.0 | The user's current search text |
| **User interests** | 1.0 | The user's stated interests (e.g., course, category preferences) |
| **Search history** | 0.5 | Previous search queries aggregated into a single text |
| **Viewed items** | 0.3 | Titles and descriptions of items the user has viewed |

Each signal is encoded using SBERT to produce an embedding. The weighted combination of these embeddings represents the user's current intent.

### Ranking Process

1. **Similarity Calculation:** Cosine similarity is computed between the combined user embedding and each listing embedding:
   ```
   score = cosine_similarity(user_embedding, listing_embedding)
   ```

2. **Ranking Adjustments:** Existing PASA ranking adjustments are applied:
   - **Category boost:** +0.01 for items matching the user's interest category
   - **Course boost:** +0.005 for items matching the user's course
   - **Year boost:** +0.002 for items matching the user's year level

3. **Final Score:** The similarity score plus ranking adjustments produces the final recommendation score.

### Filtering and Eligibility

The recommender applies the following filters:
- **User-owned item exclusion:** Items owned by the current user are excluded
- **Active items only:** Only items with "active" status are included
- **Listing type filtering:** Supports filtering by sale, swap, or free type
- **Similarity threshold:** Items with similarity scores below 0.2 are excluded

### Fallback Behavior

If no items meet the similarity threshold, the system falls back to general recommendations. This ensures users always receive suggestions even when semantic matches are weak.

### Implementation Weights

The current implementation uses the following weights and thresholds, which were set based on design considerations rather than empirical optimization:

- Current search weight: 1.0
- Search history weight: 0.5
- Viewed items weight: 0.3
- Category boost: +0.01
- Course boost: +0.005
- Year boost: +0.002
- Fallback threshold: 0.2

These values are not trained parameters and may require future tuning based on production data.

---

## AI Feature 2: Similar Item Finder

**Location:** Listing Details → "Similar Items" section

### Feature Purpose

The Similar Item Finder helps users discover alternatives to an item they are currently viewing. When a user opens a listing details page, the system displays other items that are semantically related to the current listing.

### Algorithm Process

1. **Reference Item Selection:** The currently viewed listing serves as the reference item.

2. **Reference Embedding:** The reference item's title and description are combined and encoded using SBERT:
   ```
   reference_embedding = SBERT_model(reference_title + reference_description)
   ```

3. **Candidate Embeddings:** All eligible listings are represented by their precomputed SBERT embeddings.

4. **Similarity Computation:** Cosine similarity is computed between the reference embedding and each candidate embedding:
   ```
   similarity = cosine_similarity(reference_embedding, candidate_embedding)
   ```

5. **Ranking:** Candidates are ranked by their similarity scores.

6. **Category Filtering:** Results are restricted to the same category as the reference item (following existing PASA implementation).

7. **Exclusions:** The reference item is excluded from its own results. User-owned items and inactive items are also excluded.

### Use Case

This feature is useful when:
- A user wants to see alternatives to an item they are considering
- The current listing is sold, swapped, or given away
- The user wants to compare similar items before making a decision
- The user is exploring a category and wants to see related items

### Relationship to Personalized Recommendations

The Similar Item Finder is the second application of the same SBERT algorithm. It is not a separate AI algorithm or a simple keyword-matching feature. Both features use:
- The same SBERT model (`all-MiniLM-L6-v2`)
- The same embedding generation process
- The same cosine similarity computation
- The same 384-dimensional embedding space

The difference lies in the input: Personalized Recommendations use user queries and interests, while Similar Item Finder uses a reference listing.

---

## AI Recommendation Workflow

### Personalized Recommendations Workflow

```mermaid
flowchart LR
    subgraph User["User Activity"]
        US[Search Query]
        UI[User Interests]
        SH[Search History]
        VI[Viewed Items]
    end

    subgraph Backend["AI Backend"]
        TE[Text Preparation]
        SBERT[SBERT Encoding]
        CS[Cosine Similarity]
        RA[Ranking Adjustments]
        FIL[Filtering]
    end

    subgraph Output["Flutter Interface"]
        REC[Recommended Listings]
    end

    US --> TE
    UI --> TE
    SH --> TE
    VI --> TE
    TE --> SBERT
    SBERT --> CS
    CS --> RA
    RA --> FIL
    FIL --> REC
```

### Similar Item Finder Workflow

```mermaid
flowchart LR
    subgraph Input["User Selection"]
        RL[Reference Listing]
    end

    subgraph Backend["AI Backend"]
        TE[Text Preparation]
        SBERT[SBERT Encoding]
        CS[Cosine Similarity]
        CF[Category Filtering]
        EL[Eligibility Filtering]
    end

    subgraph Output["Flutter Interface"]
        SIM[Similar Listings]
    end

    RL --> TE
    TE --> SBERT
    SBERT --> CS
    CS --> CF
    CF --> EL
    EL --> SIM
```

---

## System Architecture and AI Integration

### Architecture Overview

PASA-AI integrates an AI backend into the existing Flutter PASA application. The AI backend is a separate Python FastAPI service that handles recommendation logic, while Flutter handles the user interface and marketplace operations.

```mermaid
flowchart LR
    subgraph Flutter["Flutter Application"]
        UI[User Interface]
        RS[Recommendation Service]
        MS[Marketplace Services]
    end

    subgraph AIBackend["AI Backend"]
        API[FastAPI API]
        REC[ItemRecommender]
        SBERT[Sentence-BERT<br/>all-MiniLM-L6-v2]
        SIM[Cosine Similarity]
    end

    UI --> MS
    UI --> RS
    RS -->|HTTP JSON| API
    API --> REC
    REC --> SBERT
    REC --> SIM
    REC -->|JSON Response| API
    API --> RS
    RS --> UI
```

### Component Responsibilities

**Flutter Application:**
- **User Interface:** Displays listings, search results, and recommendations
- **Recommendation Service:** Sends HTTP requests to the AI backend with user data and marketplace items
- **Marketplace Services:** Handles in-memory auth, listings, chat, and other marketplace operations

**AI Backend:**
- **FastAPI API:** Exposes HTTP endpoints for recommendation requests
- **ItemRecommender:** Implements SBERT-based recommendation logic
- **Sentence-BERT Model:** Generates semantic embeddings from text
- **Cosine Similarity:** Computes similarity scores between embeddings

### Communication Protocol

Flutter communicates with the AI backend via HTTP POST requests with JSON payloads:

1. Flutter sends user data (interests, search history, viewed items) and marketplace items to the backend
2. The backend processes the request using SBERT and cosine similarity
3. The backend returns a JSON response with ranked recommendations
4. Flutter parses the response and displays the recommendations

### Why Separate Backend

The AI backend is separate from Flutter for several reasons:
- **Language:** SBERT and its dependencies are Python libraries, not available in Dart
- **Performance:** Python provides efficient numerical computation for embeddings and similarity
- **Modularity:** AI logic is independent of Flutter, allowing easier updates and testing
- **Resource Management:** The backend can be scaled independently if needed

---

## Technical Implementation

### Backend Implementation Files

**`ai_recommendation/recommender.py`**
- Implements the `ItemRecommender` class
- Handles SBERT model loading (singleton pattern for efficiency)
- Implements `_build_index()` to generate embeddings for all listings
- Implements `recommend()` for personalized recommendations
- Implements `recommend_similar_to_item()` for similar item discovery
- Applies category, course, and year boosts
- Handles filtering and fallback behavior

**`ai_recommendation/api.py`**
- FastAPI application exposing recommendation endpoints
- Implements lifespan context manager to preload SBERT model on startup
- Defines Pydantic models for request/response validation
- Implements `/`, `/health`, `/recommend`, and `/similar-items` endpoints
- Configures CORS for Flutter communication

**`ai_recommendation/data_loader.py`**
- Defines the `Item` dataclass representing marketplace items
- Defines `ListingType` and `ItemStatus` enums
- Implements `load_sample_data()` to load sample listings from JSON
- Provides data structures used by the recommender

**`ai_recommendation/requirements.txt`**
- Lists Python dependencies:
  - `fastapi` and `uvicorn` for the web server
  - `sentence-transformers>=2.2.0` for SBERT
  - `scikit-learn` for cosine similarity
  - `numpy` for array operations
  - `pydantic` for data validation
  - Other supporting libraries

**`ai_recommendation/test_recommender.py`**
- Unit tests for the `ItemRecommender` class
- Tests similarity ranking, filtering, boosts, and fallback behavior
- 13 tests covering core recommendation logic

**`ai_recommendation/test_api.py`**
- Integration tests for FastAPI endpoints
- Tests request/response handling, validation, and error cases
- 11 tests covering API functionality

### Flutter Integration Files

**`lib/services/recommendation_service.dart`**
- Implements `RecommendationService` class
- Communicates with the FastAPI backend via HTTP POST
- Converts Flutter `Item` objects to API format
- Parses API responses into Flutter `Recommendation` objects
- Implements `getRecommendations()` for personalized recommendations
- Implements `getSimilarItems()` for similar item discovery
- Configures API base URL (default: `http://localhost:8000`)

**Home Screen Integration**
- Located in `lib/features/home/`
- Calls `RecommendationService.getRecommendations()` when displaying the home screen
- Displays recommendations in the "Recommended for You" section

**Listing Details Integration**
- Located in `lib/features/listings/`
- Calls `RecommendationService.getSimilarItems()` when displaying item details
- Displays similar items in the "Similar Items" section

---

## API Integration

### Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/` | API information and available endpoints |
| GET | `/health` | Backend health check |
| POST | `/recommend` | Generate personalized recommendations |
| POST | `/similar-items` | Find items similar to a reference item |

### Request Format: /recommend

The `/recommend` endpoint accepts a JSON payload with the following structure:

```json
{
  "user_interest": "engineering books",
  "user_course": "BSCS",
  "user_year": "2nd year",
  "search_history": "textbooks calculators",
  "viewed_items": "calculus textbook",
  "preferred_listing_type": "sell",
  "top_k": 10,
  "marketplace_items": [
    {
      "id": "item_001",
      "title": "Calculus textbook",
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
    "similarity_score": 0.504,
    "recommendation_type": "text_match"
  }
]
```

### Request Format: /similar-items

The `/similar-items` endpoint accepts:

```json
{
  "reference_item_id": "item_001",
  "top_k": 10,
  "marketplace_items": [...]
}
```

### Response Format: /similar-items

Returns the same recommendation format as `/recommend`.

Both endpoints use SBERT for semantic similarity computation.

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
   uvicorn api:app --host 0.0.0.0 --port 8001
   ```

   The SBERT model (`all-MiniLM-L6-v2`) will be downloaded on first run (~90MB). Subsequent starts will use the cached model.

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

   The Flutter recommendation service is configured in `lib/services/recommendation_service.dart`. The current verified local integration uses port 8001. To configure this, modify the `baseUrl` constant in the file or set it at runtime.

4. **Run the Flutter application:**
   ```powershell
   flutter run -d chrome
   ```

   Or use another target from `flutter devices`.

### Verification

To verify the integration:
1. Start the FastAPI backend and observe the startup logs confirming SBERT model loading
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
python test_recommender.py
python test_api.py
```

**Test Results:**
- **Recommender tests:** 13/13 passed
  - Similarity ranking
  - Zero similarity filtering
  - Course, year, and category boosts
  - User-owned item exclusion
  - Inactive item exclusion
  - Type filtering
  - Similar items category filtering
  - Empty query handling
- **API tests:** 11/11 passed
  - Successful recommendation requests
  - Empty marketplace handling
  - Inactive listing exclusion
  - User-owned item exclusion
  - Preferred listing type filtering
  - Zero similarity fallback
  - Similar items endpoint
  - Invalid request data validation
  - Health check and root endpoints
- **Total:** 24/24 tests passed

### Integration Verification

Flutter-to-backend integration was verified by monitoring backend logs during actual app usage:

- **`/recommend` requests:** 14 successful POST requests from Flutter
- **`/similar-items` requests:** 6 successful POST requests from Flutter
- **All requests:** Returned HTTP 200 OK
- **CORS:** Preflight (OPTIONS) requests handled successfully
- **SBERT model:** Loaded successfully during backend startup

This verification confirms that the Flutter application successfully communicates with the SBERT backend and that both recommendation features function correctly in an integrated environment.

### What the Tests Verify

The automated tests verify:
- Correct similarity ranking of items
- Proper application of category, course, and year boosts
- Correct exclusion of user-owned and inactive items
- Fallback behavior when no semantic matches are found
- API request/response handling and validation
- Error handling for invalid inputs

The integration verification verifies:
- Successful HTTP communication between Flutter and the FastAPI backend
- Correct endpoint routing and request formatting
- SBERT model loading and embedding generation
- Real-time recommendation generation in the integrated system

---

## Evaluation and Results

### Evaluation Methodology

The PASA-AI recommendation system was evaluated using two approaches:

1. **Category-based proxy evaluation** - Using the original 8-item sample dataset with category-based relevance
2. **Manual relevance evaluation** - Using a 30-item synthetic evaluation catalog with manually reviewed relevance judgments

The manual relevance evaluation provides more meaningful metrics, as it uses graded relevance judgments rather than simple category matching.

**Important:** The evaluation catalog contains synthetic listings created specifically for evaluation. These are NOT real marketplace data from actual users. The relevance judgments were manually created by the project team and are NOT derived from actual user behavior (clicks, saves, purchases).

### Evaluation Dataset

#### Synthetic Evaluation Catalog

- **Size:** 30 items (created for evaluation purposes)
- **Categories:** Textbooks (8), Drafting tools (5), Calculators (4), Lab gowns (3), Uniforms (3), School supplies (3), Additional CS textbooks (4)
- **Relevance Scale:** 3-point scale
  - 0 = Not relevant
  - 1 = Partially relevant
  - 2 = Highly relevant
- **Queries:** 7 realistic student marketplace searches:
  1. "calculus textbook"
  2. "scientific calculator"
  3. "drafting tools engineering drawing"
  4. "laboratory gown lab coat"
  5. "PE uniform physical education"
  6. "computer science programming textbook"
  7. "school supplies notebooks pens"

#### Relevance Labeling Procedure

For each query-item pair, the project team assigned relevance scores based on:
- **Highly relevant (2):** Direct match to query intent (e.g., "Calculus Early Transcendentals" for "calculus textbook")
- **Partially relevant (1):** Related but not direct match (e.g., "Engineering Mathematics" for "calculus textbook" - contains calculus content but is broader)
- **Not relevant (0):** Unrelated to query (e.g., "Lab gown" for "calculus textbook")

Each judgment includes a documented reason explaining the relevance decision.

### Metric Definitions

#### Precision@K
```
Precision@K = (Number of relevant items in top K) / K
```
Measures what fraction of the top K recommendations are relevant.

#### Recall@K
```
Recall@K = (Number of relevant items in top K) / (Total relevant items in catalog)
```
Measures what fraction of all relevant items appear in the top K recommendations.

#### F1@K
```
F1@K = 2 * (Precision@K * Recall@K) / (Precision@K + Recall@K)
```
Harmonic mean of precision and recall. Balances the two metrics.

#### Hit Rate@K
```
Hit Rate@K = 1 if at least one relevant item appears in top K, else 0
```
Binary metric indicating whether the recommendation list contains any relevant items.

#### NDCG@K (Normalized Discounted Cumulative Gain)
```
DCG@K = sum(relevance_i / log2(i + 1)) for i in 1..K
IDCG@K = DCG@K with ideal ranking (relevance sorted descending)
NDCG@K = DCG@K / IDCG@K
```
Measures ranking quality with graded relevance. Higher relevance items should appear earlier in the list. NDCG ranges from 0 to 1, with 1 being perfect ranking.

**Important:** NDCG measures ranking quality (whether highly relevant items appear near the top), not recommendation accuracy or user satisfaction. A high NDCG score indicates good ranking, but does not guarantee that users will find the recommendations useful.

#### Catalog Coverage
```
Coverage = (Number of distinct items recommended with similarity > 0) / (Total items in catalog)
```
Measures what fraction of the catalog is recommended across all queries.

### Evaluation Results

#### Manual Relevance Evaluation (Primary Results)

**Dataset:** 30 synthetic items  
**Queries:** 7  
**Relevance:** Manual project team judgments (graded 0-2)  
**Random Seed:** 42 (for reproducibility)

| Metric | Value @5 | Value @10 |
|--------|---------|----------|
| Precision | 0.7429 | 0.4857 |
| Recall | 0.7687 | 0.9286 |
| F1 | 0.7300 | 0.6188 |
| Hit Rate | 1.0000 | 1.0000 |
| NDCG | 0.9079 | 0.9493 |
| Coverage | 100.00% | - |
| Execution Time | 0.0354s avg | - |

**Per-Query Results:**

| Query | Precision@5 | Recall@5 | F1@5 | Hit Rate@5 | NDCG@5 |
|-------|-------------|---------|------|------------|---------|
| calculus textbook | 1.0000 | 0.7143 | 0.8333 | 1.0000 | 1.0000 |
| scientific calculator | 0.8000 | 1.0000 | 0.8889 | 1.0000 | 1.0000 |
| drafting tools engineering drawing | 0.8000 | 0.6667 | 0.7273 | 1.0000 | 0.8516 |
| laboratory gown lab coat | 0.6000 | 1.0000 | 0.7500 | 1.0000 | 1.0000 |
| PE uniform physical education | 0.6000 | 1.0000 | 0.7500 | 1.0000 | 1.0000 |
| computer science programming textbook | 0.8000 | 0.5000 | 0.6154 | 1.0000 | 0.6918 |
| school supplies notebooks pens | 0.6000 | 0.5000 | 0.5455 | 1.0000 | 0.8118 |

#### Category-based Proxy Evaluation (Preserved for Comparison)

**Dataset:** 8 items (original sample data)  
**Queries:** 5  
**Relevance:** Category-based

| Metric | Value @5 | Value @10 |
|--------|---------|----------|
| Precision | 0.2800 | 0.1600 |
| Recall | 0.8000 | 1.0000 |
| F1 | 0.3778 | 0.2597 |
| Hit Rate | 0.8000 | 1.0000 |
| Coverage | 100.00% | - |
| Execution Time | 0.0441s avg | - |

The manual evaluation shows significantly higher precision (0.7429 vs 0.2800) because category-based relevance is overly broad (all items in a category are considered relevant). Manual relevance judgments distinguish between highly relevant, partially relevant, and not relevant.

### Metric Tests

The evaluation metrics (F1@K, NDCG@K, Hit Rate@K) were validated with unit tests:

- **Test file:** `ai_recommendation/test_evaluation_metrics.py`
- **Tests:** 10 total
- **Passed:** 10/10
- **Coverage:**
  - F1@K: perfect ranking, no relevant, partial relevance
  - Hit Rate@K: hit, miss
  - NDCG@K: perfect ranking, worst ranking, no relevance, empty recommendations, fewer than K candidates

### Interpretation of Results

- **High NDCG@5 (0.9079):** Indicates good ranking quality - highly relevant items tend to appear near the top of recommendations
- **Perfect hit rate (1.0000):** Every query returned at least one relevant item in top 5
- **Reasonable precision@5 (0.7429):** About 74% of top-5 recommendations are relevant
- **Good recall@5 (0.7687):** About 77% of relevant items appear in top 5
- **100% catalog coverage:** All items are discoverable across queries
- **Fast execution:** Average 0.0354s per query

### Evaluation Limitations

1. **Synthetic Data:** The 30-item evaluation catalog contains synthetic listings, not real marketplace data. Results may not generalize to real-world usage.

2. **Subjectivity Bias:** Manual relevance judgments were created by the project team. Different evaluators may assign different scores. No inter-rater reliability measurement was conducted.

3. **No User Feedback:** Relevance judgments are NOT derived from actual user behavior (clicks, saves, purchases). Real relevance requires user interaction data.

4. **Small Dataset:** 30 items and 7 queries limit statistical significance. Real-world marketplaces have thousands or millions of items.

5. **No Baseline Comparison:** No controlled comparison with TF-IDF or other baselines was conducted. We cannot claim that SBERT is more accurate than alternatives.

6. **No Statistical Significance:** Small sample sizes prevent meaningful statistical tests or confidence intervals.

7. **Fixed Weights:** Recommendation weights (1.0, 0.5, 0.3) and threshold (0.2) were set based on design considerations, not empirical optimization.

8. **NDCG Measures Ranking, Not Accuracy:** NDCG@5 of 0.9079 indicates good ranking quality, but does not measure user satisfaction or recommendation accuracy in a real-world context.

### Reproducibility

The evaluation is reproducible:
- **Fixed random seed:** 42 is set before each evaluation run
- **Deterministic behavior:** Repeated runs with identical inputs produce identical outputs
- **No random sampling:** All catalog items are evaluated for each query

To reproduce the evaluation:
```bash
cd ai_recommendation
python evaluation.py
```

To run the metric tests:
```bash
cd ai_recommendation
python test_evaluation_metrics.py
```

## Limitations and Future Improvements

### Current Limitations

**Model Download:**
- The pretrained SBERT model must be downloaded on first use (~90MB) if not cached
- This adds initial startup time for new deployments
- Subsequent starts use the cached model

**Memory Requirements:**
- SBERT uses more memory than the previous TF-IDF implementation
- The model and dense embeddings require more RAM
- This may impact deployment on resource-constrained environments

**Description Quality Dependence:**
- Recommendation quality depends on the quality and completeness of listing descriptions
- Items with minimal or vague descriptions may not receive accurate recommendations
- The system cannot compensate for missing or poor-quality text data

**Similarity Threshold Tuning:**
- The current fallback threshold (0.2) may require future tuning
- The threshold was set based on design considerations, not empirical data
- Production usage may reveal that a different threshold works better

**Language Limitations:**
- The model is primarily intended for English text
- Non-English listings may not receive accurate semantic matches
- The training data is primarily English-language text corpora

**Lack of User-Based Evaluation:**
- No controlled evaluation with actual user feedback has been conducted
- We cannot claim that SBERT improves recommendation quality over TF-IDF
- User satisfaction with recommendations has not been measured

### Future Improvements

**Evaluation with User Feedback:**
- Collect user interaction data (clicks, saves, purchases)
- Measure recommendation quality using standard metrics (precision@k, NDCG, etc.)
- Conduct A/B testing between SBERT and baseline approaches

**Threshold Tuning:**
- Analyze production similarity score distributions
- Tune the fallback threshold based on actual usage patterns
- Consider adaptive thresholds based on user behavior

**Diversity and Novelty:**
- Implement diversity metrics to ensure recommendations cover a range of items
- Add novelty metrics to avoid recommending items the user has already seen
- Balance similarity with diversity to improve user experience

**Hybrid Approaches:**
- Consider combining SBERT with collaborative filtering if user interaction data becomes available
- Explore hybrid models that leverage both content and collaborative signals

**Language Support:**
- Evaluate multilingual SBERT models if non-English listings are common
- Consider language detection and model selection for multilingual support

**Performance Optimization:**
- Implement embedding caching to reduce recomputation
- Explore batch processing for multiple recommendations
- Consider model quantization for reduced memory usage

---

## References

### Academic References

1. **Reimers, N., & Gurevych, I.** (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Network. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing* (pp. 3982-3992). [Paper](https://arxiv.org/abs/1908.10084)

2. **Devlin, J., Chang, M. W., Lee, K., & Toutanova, K.** (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics* (pp. 4171-4186). [Paper](https://arxiv.org/abs/1810.04805)

### Technical Documentation

3. **Sentence Transformers Documentation.** (2024). https://www.sbert.net/

4. **Hugging Face Model Card:** sentence-transformers/all-MiniLM-L6-v2. (2024). https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

5. **FastAPI Documentation.** (2024). https://fastapi.tiangolo.com/

6. **Flutter Documentation.** (2024). https://flutter.dev/docs

### PASA Project References

7. **PASA-AI Repository.** (2024). https://github.com/kelleeerrrr/PASA-AI

8. **PASA Original Application README.** (2024). See [APP_README.md](APP_README.md) for documentation of the original PASA marketplace application.

---

## About the Original PASA Application

PASA was originally developed as a student-to-student marketplace application for textbooks, uniforms, lab gowns, calculators, and drafting tools. The application includes features such as:

- User registration and authentication
- Searchable marketplace feed with category filtering
- Course-aware discovery (items matching the user's course and year appear first)
- Item details, messaging, and meetup scheduling
- Listing management (post, edit, mark as sold/swapped/given away)
- Saved items and profile summaries

PASA-AI extends the original PASA application by adding semantic recommendation capabilities using Sentence-BERT. The original marketplace functionality remains intact, while the AI backend provides intelligent discovery features.


---

<div align="center">

**PASA-AI** is an AI-enhanced student marketplace prototype implementing content-based recommendations using Sentence-BERT.

</div>
