# PASA AI Recommendation System - Integration Plan

## Overview

This document outlines how to integrate the AI-based item recommendation system into the existing PASA Flutter application.

## Architecture Options

### Option 1: Python Microservice (Recommended)

Deploy the recommendation algorithm as a separate Python microservice with a REST API.

**Pros:**
- Clean separation of concerns
- Flutter app remains pure Dart
- Easy to update AI model independently
- Can scale recommendation service separately
- Leverages Python's ML ecosystem

**Cons:**
- Additional deployment complexity
- Network latency for recommendations
- Requires running a separate server

**Architecture:**
```
Flutter App (Dart)
    ↓ HTTP Request
Python Microservice (FastAPI/Flask)
    ↓
ItemRecommender (TF-IDF + Cosine Similarity)
    ↓
Recommendations Response
```

### Option 2: Dart/Flutter Native Implementation

Port the algorithm to Dart using available libraries.

**Pros:**
- Single codebase
- No network overhead
- Easier deployment

**Cons:**
- Limited ML libraries in Dart
- Would need to implement TF-IDF and cosine similarity manually
- Less maintainable for complex ML algorithms
- Performance concerns for large datasets

**Recommendation:** Use Option 1 (Python Microservice) for this project.

---

## Implementation Plan (Option 1: Python Microservice)

### Step 1: Create REST API Wrapper

Create a FastAPI or Flask wrapper around the `ItemRecommender` class.

**File:** `ai_recommendation/api.py`

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from .recommender import ItemRecommender, Recommendation
from .data_loader import load_sample_data, Item, ListingType

app = FastAPI(title="PASA Recommendation API")

# Initialize recommender with marketplace data
items = load_sample_data()
recommender = ItemRecommender(items)

class RecommendationRequest(BaseModel):
    user_interest: str
    user_course: Optional[str] = None
    user_year: Optional[str] = None
    user_id: Optional[str] = None
    preferred_type: Optional[str] = None  # "sell", "swap", "free"
    top_k: int = 10

class RecommendationResponse(BaseModel):
    rank: int
    item_id: str
    title: str
    description: str
    category: str
    course: str
    year: str
    condition: str
    owner_name: str
    type: str
    price: float
    worth: float
    similarity_score: float

@app.post("/recommend", response_model=List[RecommendationResponse])
def recommend(request: RecommendationRequest):
    """Generate item recommendations based on user interest."""
    
    # Convert preferred_type string to enum
    pref_type = None
    if request.preferred_type:
        try:
            pref_type = ListingType(request.preferred_type)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid listing type")
    
    # Get recommendations
    recommendations, _ = recommender.recommend(
        user_interest=request.user_interest,
        user_course=request.user_course,
        user_year=request.user_year,
        user_id=request.user_id,
        preferred_type=pref_type,
        top_k=request.top_k
    )
    
    # Convert to response format
    response = [
        RecommendationResponse(
            rank=rec.rank,
            item_id=rec.item.id,
            title=rec.item.title,
            description=rec.item.description,
            category=rec.item.category,
            course=rec.item.course,
            year=rec.item.year,
            condition=rec.item.condition,
            owner_name=rec.item.owner_name,
            type=rec.item.type.value,
            price=rec.item.price,
            worth=rec.item.worth,
            similarity_score=rec.similarity_score
        )
        for rec in recommendations
    ]
    
    return response

@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "healthy", "indexed_items": len(recommender._active_items)}
```

### Step 2: Add FastAPI to Requirements

Update `ai_recommendation/requirements.txt`:

```txt
# PASA AI Recommendation System Dependencies
# Python 3.8+

# Core ML libraries
scikit-learn>=1.3.0
numpy>=1.24.0

# Web framework
fastapi>=0.104.0
uvicorn>=0.24.0

# Text processing (optional)
nltk>=3.8.0

# Data handling
pandas>=2.0.0
```

### Step 3: Start the Recommendation Server

```powershell
cd ai_recommendation
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

### Step 4: Create Flutter Recommendation Service

Create a new service in `lib/services/recommendation_service.dart`:

```dart
import 'dart:convert';
import 'package:http/http.dart' as http;
import '../models/item.dart';

class RecommendationService {
  static const String baseUrl = 'http://localhost:8000';
  
  /// Fetch recommendations from the AI microservice
  Future<List<RecommendedItem>> getRecommendations({
    required String userInterest,
    String? userCourse,
    String? userYear,
    String? userId,
    String? preferredType,
    int topK = 10,
  }) async {
    try {
      final response = await http.post(
        Uri.parse('$baseUrl/recommend'),
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode({
          'user_interest': userInterest,
          'user_course': userCourse,
          'user_year': userYear,
          'user_id': userId,
          'preferred_type': preferredType,
          'top_k': topK,
        }),
      );

      if (response.statusCode == 200) {
        final List<dynamic> data = jsonDecode(response.body);
        return data.map((json) => RecommendedItem.fromJson(json)).toList();
      } else {
        throw Exception('Failed to load recommendations: ${response.statusCode}');
      }
    } catch (e) {
      // Fallback: return empty list on error
      print('Recommendation service error: $e');
      return [];
    }
  }
  
  /// Check if the recommendation service is available
  Future<bool> isAvailable() async {
    try {
      final response = await http.get(Uri.parse('$baseUrl/health'));
      return response.statusCode == 200;
    } catch (e) {
      return false;
    }
  }
}

class RecommendedItem {
  final int rank;
  final String itemId;
  final String title;
  final String description;
  final String category;
  final String course;
  final String year;
  final String condition;
  final String ownerName;
  final String type;
  final double price;
  final double worth;
  final double similarityScore;

  RecommendedItem({
    required this.rank,
    required this.itemId,
    required this.title,
    required this.description,
    required this.category,
    required this.course,
    required this.year,
    required this.condition,
    required this.ownerName,
    required this.type,
    required this.price,
    required this.worth,
    required this.similarityScore,
  });

  factory RecommendedItem.fromJson(Map<String, dynamic> json) {
    return RecommendedItem(
      rank: json['rank'],
      itemId: json['item_id'],
      title: json['title'],
      description: json['description'],
      category: json['category'],
      course: json['course'],
      year: json['year'],
      condition: json['condition'],
      ownerName: json['owner_name'],
      type: json['type'],
      price: json['price'].toDouble(),
      worth: json['worth'].toDouble(),
      similarityScore: json['similarity_score'].toDouble(),
    );
  }
  
  /// Convert to PASA Item model for use in existing UI
  Item toItem() {
    return Item(
      id: itemId,
      title: title,
      description: description,
      category: category,
      course: course,
      year: year,
      condition: condition,
      ownerName: ownerName,
      ownerInfo: '$course $year',
      type: _parseListingType(type),
      price: price,
      worth: worth,
    );
  }
  
  ListingType _parseListingType(String type) {
    switch (type.toLowerCase()) {
      case 'sell':
        return ListingType.sell;
      case 'swap':
        return ListingType.swap;
      case 'free':
        return ListingType.free;
      default:
        return ListingType.sell;
    }
  }
}

final recommendationService = RecommendationService();
```

### Step 5: Add HTTP Dependency to Flutter

Update `pubspec.yaml`:

```yaml
dependencies:
  flutter:
    sdk: flutter
  # ... existing dependencies ...
  http: ^1.1.0
```

Run:
```powershell
flutter pub get
```

### Step 6: Integrate Recommendations into Home Tab

Modify `lib/features/home/home_tab.dart` to include a "Recommended for You" section:

```dart
// Add to _HomeTabState
List<RecommendedItem> _recommendations = [];
bool _loadingRecommendations = false;

@override
void initState() {
  super.initState();
  _loadRecommendations();
}

Future<void> _loadRecommendations() async {
  setState(() => _loadingRecommendations = true);
  
  // Check if service is available
  final available = await recommendationService.isAvailable();
  if (!available) {
    setState(() => _loadingRecommendations = false);
    return;
  }
  
  // Get recommendations based on user's course
  final recs = await recommendationService.getRecommendations(
    userInterest: '${authService.course} ${authService.year} school supplies',
    userCourse: authService.course,
    userYear: authService.year,
    userId: _userId,
    topK: 5,
  );
  
  setState(() {
    _recommendations = recs;
    _loadingRecommendations = false;
  });
}

// Add to build method, before the existing filters
Widget _buildRecommendationsSection() {
  if (_loadingRecommendations) {
    return const Padding(
      padding: EdgeInsets.all(16),
      child: Center(child: CircularProgressIndicator()),
    );
  }
  
  if (_recommendations.isEmpty) {
    return const SizedBox.shrink();
  }
  
  return Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      Padding(
        padding: const EdgeInsets.fromLTRB(16, 16, 16, 8),
        child: Row(
          children: [
            Expanded(
              child: Text(
                'Recommended for you',
                style: Theme.of(context).textTheme.titleMedium,
              ),
            ),
            TextButton(
              onPressed: _loadRecommendations,
              child: const Text('Refresh'),
            ),
          ],
        ),
      ),
      SizedBox(
        height: 200,
        child: ListView.builder(
          scrollDirection: Axis.horizontal,
          padding: const EdgeInsets.symmetric(horizontal: 16),
          itemCount: _recommendations.length,
          itemBuilder: (ctx, i) {
            final rec = _recommendations[i];
            final item = rec.toItem();
            return SizedBox(
              width: 160,
              child: Card(
                child: InkWell(
                  onTap: () => openItemDetails(ctx, item),
                  child: Padding(
                    padding: const EdgeInsets.all(8),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          item.title,
                          style: const TextStyle(fontWeight: FontWeight.bold),
                          maxLines: 2,
                          overflow: TextOverflow.ellipsis,
                        ),
                        const SizedBox(height: 4),
                        Text(
                          item.category,
                          style: Theme.of(ctx).textTheme.bodySmall,
                        ),
                        const Spacer(),
                        Text(
                          '${rec.similarityScore.toStringAsFixed(2)} match',
                          style: Theme.of(ctx).textTheme.bodySmall?.copyWith(
                            color: Colors.green,
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            );
          },
        ),
      ),
      const Divider(height: 32),
    ],
  );
}
```

---

## Data Flow

1. **User opens PASA app**
2. **Flutter app calls** `recommendationService.getRecommendations()` with user's profile
3. **HTTP request sent** to Python microservice at `http://localhost:8000/recommend`
4. **Python microservice:**
   - Receives request with user interest and profile
   - Loads marketplace items (from database or cached data)
   - Runs TF-IDF vectorization and cosine similarity
   - Returns ranked recommendations with similarity scores
5. **Flutter app receives** JSON response
6. **Converts to Item models** and displays in "Recommended for You" section

---

## Deployment Considerations

### Development Environment
- Run Python microservice locally with `uvicorn api:app --reload`
- Flutter app connects to `http://localhost:8000`

### Production Environment
**Option A: Self-hosted**
- Deploy Python microservice to a cloud server (AWS EC2, DigitalOcean, etc.)
- Use Gunicorn with Uvicorn workers: `gunicorn api:app -w 4 -k uvicorn.workers.UvicornWorker`
- Configure HTTPS with reverse proxy (Nginx)
- Update Flutter `baseUrl` to production URL

**Option B: Serverless (AWS Lambda / Google Cloud Functions)**
- Package recommender as serverless function
- Use API Gateway for HTTP endpoint
- Auto-scaling, pay-per-use
- Requires cold start optimization

**Option C: Containerized (Docker)**
- Create Dockerfile for Python microservice
- Deploy to container registry (Docker Hub, AWS ECR)
- Run on container orchestration (Kubernetes, ECS)

---

## Fallback Strategy

If the recommendation service is unavailable:
- Gracefully degrade to existing course-aware sorting
- Show "Recommendations unavailable" message
- Continue to show regular marketplace feed
- Log error for monitoring

---

## Security Considerations

1. **API Authentication:** Add API key or JWT authentication to protect recommendation endpoint
2. **Rate Limiting:** Implement rate limiting to prevent abuse
3. **Input Validation:** Validate all inputs in both Flutter and Python
4. **CORS:** Configure CORS appropriately for production
5. **HTTPS:** Use HTTPS in production for all API calls

---

## Performance Optimization

1. **Caching:** Cache TF-IDF vectors and recommendations
2. **Batch Processing:** Pre-compute recommendations for common queries
3. **Database Integration:** Load items directly from Supabase instead of hardcoded data
4. **Async Loading:** Load recommendations asynchronously in Flutter
5. **Pagination:** Implement pagination for large recommendation lists

---

## Future Enhancements

1. **Collaborative Filtering:** Add user interaction data for hybrid recommendations
2. **Real-time Updates:** WebSocket for live recommendation updates
3. **A/B Testing:** Test different recommendation strategies
4. **Personalization:** Learn from user clicks and saves
5. **Multi-modal:** Incorporate image features for visual similarity
