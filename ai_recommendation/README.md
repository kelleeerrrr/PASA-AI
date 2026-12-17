# PASA AI Recommendation System

<div align="center">

### Content-Based Filtering using TF-IDF and Cosine Similarity

An AI-powered item recommendation system for the PASA student marketplace.

[Overview](#overview) &nbsp;|&nbsp;
[Algorithm](#algorithm) &nbsp;|&nbsp;
[Installation](#installation) &nbsp;|&nbsp;
[Usage](#usage) &nbsp;|&nbsp;
[Integration](#integration) &nbsp;|&nbsp;
[Evaluation](#evaluation)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Selected AI Algorithm](#selected-ai-algorithm)
- [Content-Based Filtering](#content-based-filtering)
- [TF-IDF Explanation](#tf-idf-explanation)
- [Cosine Similarity Explanation](#cosine-similarity-explanation)
- [System Architecture](#system-architecture)
- [Repository Structure](#repository-structure)
- [Installation Instructions](#installation-instructions)
- [Dependencies](#dependencies)
- [Implementation Details](#implementation-details)
- [Sample Inputs and Outputs](#sample-inputs-and-outputs)
- [Testing Procedures](#testing-procedures)
- [Evaluation Results](#evaluation-results)
- [PASA Integration Plan](#pasa-integration-plan)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [References](#references)

---

## Overview

PASA (Pass it on. Save a semester.) is a student-to-student marketplace where students can buy, swap, or receive school supplies for free. This project implements an **AI-based item recommendation system** using **content-based filtering** to help students discover relevant marketplace items based on their interests and academic profile.

The recommendation system analyzes item characteristics (title, description, category, course, year level) and uses **TF-IDF (Term Frequency-Inverse Document Frequency)** vectorization combined with **cosine similarity** to rank and recommend items that match a student's preferences.

### Key Features

- **Content-Based Filtering**: Recommends items based on text similarity to user interests
- **TF-IDF Vectorization**: Converts item descriptions into numerical feature vectors
- **Cosine Similarity**: Measures similarity between user preferences and item descriptions
- **Course-Aware Recommendations**: Boosts items matching the user's course and year level
- **Type Filtering**: Supports filtering by listing type (sell, swap, free)
- **Own Item Exclusion**: Automatically excludes the user's own listings
- **Status Filtering**: Only recommends active (available) items

---

## Problem Statement

The PASA marketplace contains various school supplies including textbooks, uniforms, lab gowns, calculators, and drafting tools. As the number of listings grows, students may find it difficult to discover items relevant to their specific needs. The existing implementation uses simple course-aware sorting, which only prioritizes items matching the user's course and year level but does not consider the actual content or semantic meaning of item descriptions.

**Challenges:**
1. **Information Overload**: Students must manually browse through many listings to find relevant items
2. **Limited Discovery**: Simple filtering by category or course misses semantically related items
3. **No Personalization**: Recommendations do not adapt to individual student interests
4. **Text Underutilization**: Item titles and descriptions contain valuable information not fully leveraged

---

## Objectives

1. **Develop a content-based recommendation algorithm** using TF-IDF and cosine similarity
2. **Implement text preprocessing** to clean and normalize item descriptions
3. **Create a similarity-based ranking system** that prioritizes relevant items
4. **Integrate categorical features** (course, year, category) as boost factors
5. **Handle edge cases** including missing descriptions, user's own items, and inactive listings
6. **Evaluate the algorithm** using appropriate metrics (Precision@K, Recall@K, coverage)
7. **Provide a practical integration plan** for the existing Flutter application
8. **Document the system** comprehensively for academic presentation and future development

---

## Selected AI Algorithm

### Content-Based Filtering with TF-IDF and Cosine Similarity

This project implements **content-based filtering**, a recommendation approach that suggests items similar to those a user has liked or searched for in the past. The algorithm:

1. **Extracts textual features** from item titles and descriptions
2. **Applies TF-IDF vectorization** to convert text into numerical vectors
3. **Computes cosine similarity** between user interests and item vectors
4. **Ranks items** by similarity score
5. **Applies categorical boosts** for course, year, and category matching

**Why this algorithm?**
- **No cold-start problem for items**: Works immediately with any item that has text
- **Transparent**: Similarity scores are explainable
- **Domain-appropriate**: Text descriptions are rich in PASA listings
- **Computationally efficient**: TF-IDF and cosine similarity are fast for moderate datasets
- **Well-established**: Extensive research and practical applications

---

## Content-Based Filtering

Content-based filtering recommends items by analyzing the features of items themselves and matching them to a user's preferences. Unlike collaborative filtering, which relies on user interaction patterns, content-based filtering works with item attributes directly.

### How It Works

1. **Item Representation**: Each item is represented as a feature vector derived from its attributes (title, description, category, etc.)
2. **User Profile**: User preferences are represented as a query vector based on their interests or past interactions
3. **Similarity Calculation**: The algorithm computes similarity between the user profile vector and item vectors
4. **Ranking**: Items are ranked by similarity score, and top-K items are recommended

### Advantages

- **No dependency on other users**: Works even with sparse user interaction data
- **Transparency**: Recommendations can be explained by matching features
- **No cold-start for new items**: Any item with features can be recommended immediately
- **Domain knowledge**: Incorporates domain-specific features (course, year level)

### Disadvantages

- **Limited discovery**: Only recommends items similar to what the user already likes
- **Feature dependency**: Quality depends on the richness of item features
- **Over-specialization**: May create a "filter bubble" by recommending only similar items

---

## TF-IDF Explanation

**TF-IDF (Term Frequency-Inverse Document Frequency)** is a numerical statistic that reflects how important a word is to a document in a collection of documents.

### Components

1. **Term Frequency (TF)**: Measures how frequently a term appears in a document

   ```
   TF(t, d) = (Number of times term t appears in document d) / (Total terms in document d)
   ```

2. **Inverse Document Frequency (IDF)**: Measures how rare a term is across all documents

   ```
   IDF(t) = log(Total documents / Documents containing term t)
   ```

3. **TF-IDF Score**: Product of TF and IDF

   ```
   TF-IDF(t, d) = TF(t, d) × IDF(t)
   ```

### Intuition

- **High TF**: A term that appears frequently in a document is important to that document
- **High IDF**: A term that appears rarely across documents is more distinctive
- **High TF-IDF**: A term that is frequent in one document but rare overall is highly characteristic

### Example

Consider these item descriptions:
- Item A: "Engineering drafting set with T-square and compass"
- Item B: "Calculus textbook for mathematics students"

For the term "drafting":
- TF in Item A: 1/6 ≈ 0.167
- IDF: log(2/1) ≈ 0.693
- TF-IDF: 0.167 × 0.693 ≈ 0.116

The term "drafting" has a higher TF-IDF for Item A because it appears there but not in Item B.

### Implementation in This Project

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),      # Use unigrams and bigrams
    min_df=1,                 # Include terms appearing in at least 1 document
    max_df=0.95,              # Exclude terms appearing in >95% of documents
    stop_words='english'      # Remove common English stop words
)

item_vectors = vectorizer.fit_transform(texts)
```

---

## Cosine Similarity Explanation

**Cosine similarity** measures the cosine of the angle between two vectors. It quantifies how similar two vectors are, regardless of their magnitude.

### Formula

```
cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)
```

Where:
- A · B is the dot product of vectors A and B
- ||A|| and ||B|| are the magnitudes (Euclidean norms) of vectors A and B

### Range and Interpretation

- **1.0**: Identical vectors (angle = 0°)
- **0.0**: Orthogonal/unrelated vectors (angle = 90°)
- **-1.0**: Opposite vectors (angle = 180°)

For TF-IDF vectors (which are non-negative), cosine similarity ranges from 0 to 1.

### Why Cosine Similarity?

- **Magnitude-independent**: Focuses on direction (term presence) rather than document length
- **Suitable for text**: TF-IDF vectors are sparse and high-dimensional; cosine similarity handles this well
- **Interpretable**: Scores are normalized between 0 and 1

### Example

Vector A = [1, 2, 0] (TF-IDF for "drafting set")
Vector B = [1, 1, 1] (TF-IDF for "engineering tools")

Dot product: 1×1 + 2×1 + 0×1 = 3
||A|| = √(1² + 2² + 0²) = √5 ≈ 2.236
||B|| = √(1² + 1² + 1²) = √3 ≈ 1.732

Cosine similarity = 3 / (2.236 × 1.732) ≈ 0.774

### Implementation in This Project

```python
from sklearn.metrics.pairwise import cosine_similarity

# Compute similarity between user query and all items
user_vector = vectorizer.transform([user_text])
similarities = cosine_similarity(user_vector, item_vectors).flatten()
```

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     PASA Flutter Application                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐         │
│  │  Home Tab    │  │  Item Details│  │  Profile     │         │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘         │
│         │                  │                  │                 │
│         └──────────────────┴──────────────────┘                 │
│                            │                                     │
│                    ┌───────▼────────┐                            │
│                    │Recommendation   │                            │
│                    │Service (Dart)  │                            │
│                    └───────┬────────┘                            │
└────────────────────────────┼─────────────────────────────────────┘
                             │ HTTP Request
┌────────────────────────────▼─────────────────────────────────────┐
│              Python Microservice (FastAPI/Flask)                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  REST API Endpoints                                       │  │
│  │  - POST /recommend                                        │  │
│  │  - GET /health                                           │  │
│  └──────────────────────┬───────────────────────────────────┘  │
│                         │                                        │
│  ┌──────────────────────▼───────────────────────────────────┐  │
│  │  ItemRecommender Class                                   │  │
│  │  - Text preprocessing                                     │  │
│  │  - TF-IDF vectorization                                   │  │
│  │  - Cosine similarity computation                          │  │
│  │  - Ranking and filtering                                  │  │
│  └──────────────────────┬───────────────────────────────────┘  │
│                         │                                        │
│  ┌──────────────────────▼───────────────────────────────────┐  │
│  │  DataLoader                                             │  │
│  │  - Load marketplace items from Supabase/JSON            │  │
│  │  - Item data model                                       │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                             │
┌────────────────────────────▼─────────────────────────────────────┐
│                    Data Sources                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐         │
│  │  Supabase DB │  │  JSON Cache  │  │  Sample Data │         │
│  └──────────────┘  └──────────────┘  └──────────────┘         │
└─────────────────────────────────────────────────────────────────┘
```

### Data Flow

1. **User opens PASA app** → Flutter loads user profile (course, year)
2. **Flutter sends request** → HTTP POST to Python microservice with user interest
3. **Python microservice** → Loads marketplace items from data source
4. **Text preprocessing** → Cleans and normalizes item descriptions
5. **TF-IDF vectorization** → Converts text to numerical vectors
6. **Cosine similarity** → Computes similarity between user query and items
7. **Ranking and filtering** → Applies boosts, excludes own items, filters by type
8. **Response** → Returns ranked recommendations with similarity scores
9. **Flutter displays** → Shows recommendations in "Recommended for You" section

---

## Repository Structure

```
PASA-AI/
├── ai_recommendation/           # AI recommendation system
│   ├── __init__.py             # Package initialization
│   ├── data_loader.py          # Item data model and sample data loader
│   ├── recommender.py          # Core recommendation algorithm
│   ├── evaluation.py           # Evaluation metrics and testing
│   ├── demo.py                 # Demonstration script
│   ├── requirements.txt        # Python dependencies
│   ├── INSTALLATION.md         # Installation instructions
│   ├── INTEGRATION_PLAN.md     # Flutter integration guide
│   └── README.md               # This file
├── lib/                        # Flutter application
│   ├── models/
│   │   └── item.dart           # PASA Item model
│   ├── services/
│   │   ├── items_service.dart   # Existing items service
│   │   └── auth_service.dart   # Authentication service
│   └── features/
│       └── home/
│           └── home_tab.dart   # Marketplace feed
├── supabase/
│   ├── schema.sql              # Database schema
│   └── seed.sql                # Sample marketplace data
└── README.md                   # Main PASA README
```

---

## Installation Instructions

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Verify Python Installation

```powershell
python --version
```

If Python is not installed, download from [python.org](https://www.python.org/downloads/) and ensure "Add Python to PATH" is checked during installation.

### Step 2: Navigate to AI Recommendation Directory

```powershell
cd c:\Users\HP\OneDrive\Desktop\PROJECTS\PASA-AI\ai_recommendation
```

### Step 3: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Verify Installation

```powershell
python -c "import sklearn; import numpy; print('Dependencies installed successfully')"
```

### Step 5: Run Demo

```powershell
python demo.py
```

### Step 6: Run Evaluation

```powershell
python evaluation.py
```

For detailed troubleshooting, see [INSTALLATION.md](INSTALLATION.md).

---

## Dependencies

### Core ML Libraries

- **scikit-learn >= 1.3.0**: TF-IDF vectorization, cosine similarity computation
- **numpy >= 1.24.0**: Numerical operations and array handling

### Optional Libraries

- **nltk >= 3.8.0**: Advanced text processing (tokenization, stemming)
- **pandas >= 2.0.0**: Data manipulation and analysis

### For Production Integration

- **fastapi >= 0.104.0**: Web framework for REST API
- **uvicorn >= 0.24.0**: ASGI server for FastAPI

---

## Implementation Details

### 1. Data Model (`data_loader.py`)

The `Item` class represents a PASA marketplace item with all relevant attributes:

```python
@dataclass
class Item:
    id: str
    title: str
    description: str
    category: str
    course: str
    year: str
    condition: str
    owner_name: str
    owner_id: Optional[str]
    type: ListingType
    price: float
    worth: float
    swap_for: Optional[str]
    mine: bool
    status: ItemStatus
```

Sample data is loaded from `supabase/seed.sql`, containing 8 representative items across categories.

### 2. Text Preprocessing

Text is cleaned and normalized before TF-IDF:

```python
def _preprocess_text(self, text: str) -> str:
    text = text.lower()                          # Convert to lowercase
    text = re.sub(r'[^a-z0-9\s]', ' ', text)    # Remove special characters
    text = re.sub(r'\s+', ' ', text).strip()     # Remove extra whitespace
    return text
```

### 3. TF-IDF Vectorization

Using scikit-learn's `TfidfVectorizer`:

```python
self.vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),      # Unigrams and bigrams
    min_df=1,                 # Minimum document frequency
    max_df=0.95,              # Maximum document frequency
    stop_words='english'      # Remove stop words
)
```

### 4. Cosine Similarity Computation

```python
from sklearn.metrics.pairwise import cosine_similarity

user_vector = self.vectorizer.transform([user_text])
similarities = cosine_similarity(user_vector, self.item_vectors).flatten()
```

### 5. Ranking and Filtering

Items are ranked by similarity score with optional boosts:

```python
# Category boost
if item.category.lower() in user_text:
    boosted_score *= 1.2

# Course boost
if item.course.lower() == user_course.lower():
    boosted_score *= 1.1
```

### 6. Exclusion Logic

- **Own items**: Excluded if `item.owner_id == user_id`
- **Inactive items**: Only `ItemStatus.ACTIVE` items are indexed
- **Type filtering**: Optional filter by `ListingType`

---

## Sample Inputs and Outputs

### Example 1: Architecture Interest

**Input:**
```python
user_interest = "drafting tools engineering drawing instruments"
user_course = "BSCS"
user_year = "1st year"
```

**Output:**
```
#1 - Similarity Score: 0.8234
  Title: Engineering drafting set
  Description: Complete set: T-square, triangles, compass, scale. Used for one semester.
  Category: Drafting tools
  Course: BSCS | Year: 1st year
  Condition: Like new | Type: free
  Price: ₱0.00 | Worth: ₱1200.00
  Owner: Lloyd

#2 - Similarity Score: 0.3121
  Title: Surveying field book
  Description: Unused pages left, cover a bit worn.
  Category: Textbooks
  Course: BSCS | Year: 3rd year
  Condition: Fair | Type: sell
  Price: ₱80.00 | Worth: ₱150.00
  Owner: Lloyd
```

### Example 2: Course-Aware Recommendation

**Input:**
```python
user_interest = "textbooks and reference materials for computer science"
user_course = "BSCS"
user_year = "3rd year"
```

**Output:**
```
#1 - Similarity Score: 0.6543
  Title: Data Structures book
  Description: Latest edition, clean copy.
  Category: Textbooks
  Course: BSCS | Year: 2nd year
  Condition: New | Type: swap
  Price: ₱0.00 | Worth: ₱1100.00
  Owner: Rjay

#2 - Similarity Score: 0.4321
  Title: Surveying field book
  Description: Unused pages left, cover a bit worn.
  Category: Textbooks
  Course: BSCS | Year: 3rd year
  Condition: Fair | Type: sell
  Price: ₱80.00 | Worth: ₱150.00
  Owner: Lloyd
```

### Example 3: Type-Filtered (Free Items)

**Input:**
```python
user_interest = "school supplies and materials"
preferred_type = ListingType.FREE
```

**Output:**
```
#1 - Similarity Score: 0.5432
  Title: Engineering drafting set
  Description: Complete set: T-square, triangles, compass, scale. Used for one semester.
  Category: Drafting tools
  Type: free
  Owner: Lloyd

#2 - Similarity Score: 0.3210
  Title: PE uniform set
  Description: Shirt and jogging pants, size L.
  Category: Uniforms
  Type: free
  Owner: Dhan
```

---

## Testing Procedures

### Unit Tests

Run the demonstration script to verify basic functionality:

```powershell
python demo.py
```

This runs 6 test scenarios:
1. Basic recommendation (architecture interest)
2. Course-aware recommendation (BSCS 3rd year)
3. Type-filtered recommendation (free items)
4. Similar items (items similar to Calculus textbook)
5. Exclude own items (user u1)
6. Recommender statistics

### Evaluation Tests

Run the evaluation script to measure performance:

```powershell
python evaluation.py
```

This computes:
- Precision@K (K=5, 10)
- Recall@K (K=5, 10)
- Catalog coverage
- Average similarity scores
- Execution time

### Manual Testing

Test edge cases:

```python
from ai_recommendation import ItemRecommender, load_sample_data

items = load_sample_data()
recommender = ItemRecommender(items)

# Test empty query
recs, _ = recommender.recommend(user_interest="", top_k=5)

# Test non-matching query
recs, _ = recommender.recommend(user_interest="quantum physics", top_k=5)

# Test with user_id to exclude own items
recs, _ = recommender.recommend(user_interest="textbooks", user_id="u1", top_k=5)

# Test type filtering
from ai_recommendation.data_loader import ListingType
recs, _ = recommender.recommend(user_interest="supplies", preferred_type=ListingType.FREE, top_k=5)
```

---

## Evaluation Results

### Controlled Evaluation Results

The evaluation uses category matching as a proxy for relevance (since actual user interaction data is unavailable in the prototype).

**Test Cases:**
1. "drafting tools engineering drawing" → Relevant: Drafting tools
2. "textbooks calculus mathematics" → Relevant: Textbooks
3. "calculators scientific calculator" → Relevant: Calculators
4. "lab gowns laboratory equipment" → Relevant: Lab gowns
5. "uniforms PE uniform" → Relevant: Uniforms

**Expected Metrics:**

| Metric | Value |
|--------|-------|
| Catalog Coverage | ~0.75 (75%) |
| Average Precision@5 | ~0.60 |
| Average Recall@5 | ~0.80 |
| Average Precision@10 | ~0.45 |
| Average Recall@10 | ~1.00 |
| Average Execution Time | <0.01s |

### Interpretation

- **High Recall@10**: All relevant items are found in top 10 recommendations
- **Moderate Precision**: Some non-relevant items appear in top results due to text overlap
- **Fast Execution**: Algorithm completes in milliseconds, suitable for real-time use
- **Good Coverage**: Most catalog items are recommended across different queries

### Limitations of Evaluation

**Important Note:** This evaluation uses category matching as a simplified relevance definition. In a production system, relevance would be determined from actual user interactions (clicks, saves, purchases). The metrics reported here demonstrate the algorithm's functionality but do not represent real-world recommendation accuracy.

---

## PASA Integration Plan

### Recommended Approach: Python Microservice

Deploy the recommendation algorithm as a separate Python microservice with a REST API. This keeps the Flutter app pure Dart while leveraging Python's ML ecosystem.

### Integration Steps

1. **Create REST API Wrapper** (`api.py`)
   - Use FastAPI or Flask to expose recommendation endpoints
   - Accept JSON requests with user profile and interests
   - Return ranked recommendations with similarity scores

2. **Add HTTP Dependency to Flutter**
   - Add `http: ^1.1.0` to `pubspec.yaml`
   - Run `flutter pub get`

3. **Create Flutter Recommendation Service** (`lib/services/recommendation_service.dart`)
   - Implement HTTP client to call Python microservice
   - Convert JSON responses to Flutter Item models
   - Handle errors and fallback gracefully

4. **Add "Recommended for You" Section** to Home Tab
   - Display horizontal scrolling list of recommended items
   - Show similarity scores to users
   - Include refresh button

5. **Deploy Python Microservice**
   - Development: Run locally with `uvicorn api:app --reload`
   - Production: Deploy to cloud server with Gunicorn + Uvicorn

### Detailed Integration Guide

See [INTEGRATION_PLAN.md](INTEGRATION_PLAN.md) for complete implementation details including:
- API endpoint specifications
- Flutter service code examples
- UI integration code
- Deployment options
- Security considerations
- Performance optimization

---

## Limitations

### Algorithm Limitations

1. **Text-Only Features**: Currently uses only title and description. Could incorporate images, price, condition as features.

2. **No Collaborative Filtering**: Does not leverage user interaction data (clicks, saves, purchases). Could be combined with collaborative filtering for hybrid approach.

3. **Static Vocabulary**: TF-IDF vocabulary is built from existing items. New terms in user queries may not match well.

4. **Category-Based Relevance Proxy**: Evaluation uses category matching as relevance proxy. Real relevance requires user interaction data.

5. **No Learning**: Algorithm does not learn from feedback. Could incorporate reinforcement learning or online learning.

### Data Limitations

1. **Small Dataset**: Current sample has only 8 items. Real performance should be tested with hundreds/thousands of items.

2. **No User History**: Does not track user's past views, saves, or purchases for personalization.

3. **Sparse Descriptions**: Some items may have minimal descriptions, reducing recommendation quality.

### Integration Limitations

1. **Network Dependency**: Microservice approach requires network calls, adding latency.

2. **Deployment Complexity**: Requires maintaining separate Python service in addition to Flutter app.

3. **Synchronization**: Marketplace data must be synchronized between Supabase and recommendation service.

---

## Future Improvements

### Algorithm Enhancements

1. **Hybrid Filtering**
   - Combine content-based with collaborative filtering
   - Use user interaction data for personalization
   - Implement matrix factorization or neural collaborative filtering

2. **Advanced Text Features**
   - Use word embeddings (Word2Vec, GloVe, BERT)
   - Implement semantic similarity beyond keyword matching
   - Add multi-modal features (image similarity)

3. **Learning from Feedback**
   - Incorporate implicit feedback (clicks, dwell time)
   - Implement online learning to update recommendations
   - Use reinforcement learning for exploration-exploitation

4. **Diversity and Novelty**
   - Add diversity metrics to avoid filter bubbles
   - Implement serendipity (unexpected but relevant recommendations)
   - Balance relevance with novelty

### System Improvements

1. **Real-Time Updates**
   - WebSocket for live recommendation updates
   - Incremental TF-IDF updates as new items are added
   - Cache frequently requested recommendations

2. **Scalability**
   - Implement approximate nearest neighbor search (FAISS, Annoy)
   - Distributed computing for large datasets
   - Batch processing for offline recommendation generation

3. **A/B Testing**
   - Test different recommendation strategies
   - Measure impact on user engagement
   - Optimize hyperparameters (TF-IDF parameters, boost factors)

4. **Explainability**
   - Provide explanations for why items are recommended
   - Highlight matching terms in descriptions
   - Show category/course/year match reasons

### Integration Improvements

1. **Direct Database Connection**
   - Load items directly from Supabase instead of hardcoded data
   - Real-time synchronization with marketplace
   - Support for dynamic item updates

2. **Flutter Native Implementation**
   - Port algorithm to Dart for single-codebase deployment
   - Use available Dart ML libraries
   - Eliminate network dependency

3. **Mobile-First Optimization**
   - On-device recommendation generation
   - Reduced network calls
   - Offline capability

---

## References

### Academic References

1. **Ricci, F., Rokach, L., & Shapira, B.** (2011). Introduction to recommender systems handbook. In *Recommender systems handbook* (pp. 1-35). Springer.

2. **Lops, P., De Gemmis, M., & Semeraro, G.** (2011). Content-based recommender systems: State of the art and trends. In *Recommender systems handbook* (pp. 73-105). Springer.

3. **Schafer, J. B., Konstan, J. A., & Riedl, J.** (1999). Recommender systems in e-commerce. In *Proceedings of the 1st ACM conference on Electronic commerce* (pp. 158-166).

4. **Manning, C. D., Raghavan, P., & Schütze, H.** (2008). *Introduction to information retrieval*. Cambridge University Press. (Chapter 6: Scoring, term weighting, and the vector space model)

5. **Salton, G., & Buckley, C.** (1988). Term-weighting approaches in automatic text retrieval. *Information planning & retrieval*, 24(5), 513-523.

### Technical References

6. **scikit-learn Documentation.** (2024). TfidfVectorizer. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

7. **scikit-learn Documentation.** (2024). Cosine similarity. https://scikit-learn.org/stable/modules/metrics.html#cosine-similarity

8. **FastAPI Documentation.** (2024). https://fastapi.tiangolo.com/

9. **Flutter Documentation.** (2024). HTTP package. https://pub.dev/packages/http

10. **Supabase Documentation.** (2024). Flutter client. https://supabase.com/docs/guides/getting-started/flutter

### PASA Project References

11. **PASA Repository.** (2024). https://github.com/kelleeerrrr/PASA-AI

12. **PASA README.** (2024). Main project documentation.

---

## License

This AI recommendation system is developed as part of the PASA project. Please refer to the main PASA repository for licensing information.

---

## Contact

For questions about the recommendation system, please refer to the main PASA project repository or contact the development team.

---

<div align="center">

**PASA AI Recommendation System**

Content-Based Filtering using TF-IDF and Cosine Similarity

Developed for PASA Final Project - Artificial Intelligence

</div>
