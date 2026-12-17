import 'dart:async';
import 'dart:convert';
import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import '../models/item.dart';

/// Recommendation result with metadata from the API.
class Recommendation {
  final Item item;
  final int rank;
  final double similarityScore;
  final String recommendationType; // 'text_match', 'fallback', or 'heuristic_match'

  Recommendation({
    required this.item,
    required this.rank,
    required this.similarityScore,
    required this.recommendationType,
  });
}

/// Service for communicating with the FastAPI recommendation backend.
class RecommendationService {
  /// Base URL for the recommendation API.
  /// 
  /// For local development:
  /// - Android emulator: use 'http://10.0.2.2:8000'
  /// - iOS simulator: use 'http://localhost:8000'
  /// - Physical device: use your computer's LAN IP, e.g., 'http://192.168.1.100:8000'
  /// - Web: use 'http://localhost:8000'
  /// 
  /// For production, set this to your deployed API URL.
  static const String baseUrl = String.fromEnvironment(
    'RECOMMENDATION_API_URL',
    defaultValue: 'http://localhost:8000',
  );

  /// Timeout for API requests in seconds.
  static const Duration timeout = Duration(seconds: 10);

  /// Get recommendations based on user interest and profile.
  /// 
  /// Returns a list of [Recommendation] objects, or an empty list on error.
  Future<List<Recommendation>> getRecommendations({
    required String userInterest,
    String? searchHistory,
    String? viewedItems,
    List<Map<String, dynamic>>? savedItems,
    List<Map<String, dynamic>>? viewedItemsStructured,
    List<Map<String, dynamic>>? searchHistoryStructured,
    String? userId,
    String? userCourse,
    String? userYear,
    String? preferredType,
    int topK = 5,
    required List<Item> marketplaceItems,
  }) async {
    debugPrint('RecommendationService.getRecommendations: marketplaceItems.length=${marketplaceItems.length}');
    try {
      // Convert Flutter Item objects to API marketplace item format
      final marketplaceItemsJson = marketplaceItems
          .map((item) => _itemToApiFormat(item))
          .toList();

      debugPrint('RecommendationService.getRecommendations: marketplaceItemsJson.length=${marketplaceItemsJson.length}');

      // Build request body
      final requestBody = {
        'user_interest': userInterest,
        if (searchHistory != null && searchHistory.isNotEmpty) 'search_history': searchHistory,
        if (viewedItems != null && viewedItems.isNotEmpty) 'viewed_items': viewedItems,
        if (savedItems != null && savedItems.isNotEmpty) 'saved_items': savedItems,
        // New structured interaction records
        if (searchHistoryStructured != null && searchHistoryStructured.isNotEmpty) 'search_history_structured': searchHistoryStructured,
        if (viewedItemsStructured != null && viewedItemsStructured.isNotEmpty) 'viewed_items_structured': viewedItemsStructured,
        if (userId != null && userId.isNotEmpty) 'user_id': userId,
        if (userCourse != null && userCourse.isNotEmpty) 'user_course': userCourse,
        if (userYear != null && userYear.isNotEmpty) 'user_year': userYear,
        if (preferredType != null && preferredType.isNotEmpty) 'preferred_type': preferredType,
        'top_k': topK,
        'marketplace_items': marketplaceItemsJson,
      };

      debugPrint('=== DEBUG: Outgoing POST /recommend payload ===');
      debugPrint('user_interest: "$userInterest"');
      debugPrint('search_history: ${searchHistory ?? "null"}');
      debugPrint('viewed_items: ${viewedItems ?? "null"}');
      debugPrint('saved_items count: ${savedItems?.length ?? 0}');
      if (savedItems != null && savedItems.isNotEmpty) {
        for (var i = 0; i < savedItems.length; i++) {
          debugPrint('  saved[$i]: title="${savedItems[i]['title']}", category="${savedItems[i]['category']}"');
        }
      }
      debugPrint('search_history_structured count: ${searchHistoryStructured?.length ?? 0}');
      if (searchHistoryStructured != null && searchHistoryStructured.isNotEmpty) {
        for (var i = 0; i < searchHistoryStructured.length; i++) {
          debugPrint('  search_structured[$i]: query="${searchHistoryStructured[i]['query']}"');
        }
      }
      debugPrint('viewed_items_structured count: ${viewedItemsStructured?.length ?? 0}');
      if (viewedItemsStructured != null && viewedItemsStructured.isNotEmpty) {
        for (var i = 0; i < viewedItemsStructured.length; i++) {
          debugPrint('  viewed_structured[$i]: title="${viewedItemsStructured[i]['title']}", category="${viewedItemsStructured[i]['category']}"');
        }
      }
      debugPrint('user_id: ${userId ?? "null"}');
      debugPrint('user_course: ${userCourse ?? "null"}');
      debugPrint('user_year: ${userYear ?? "null"}');
      debugPrint('preferred_type: ${preferredType ?? "null"}');
      debugPrint('top_k: $topK');
      debugPrint('marketplace_items count: ${marketplaceItemsJson.length}');
      debugPrint('=== END DEBUG payload ===');

      debugPrint('RecommendationService.getRecommendations: sending request to $baseUrl/recommend');

      // Send POST request
      final response = await http
          .post(
            Uri.parse('$baseUrl/recommend'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode(requestBody),
          )
          .timeout(timeout);

      if (response.statusCode == 200) {
        final List<dynamic> responseData = jsonDecode(response.body);
        
        debugPrint('=== DEBUG: /recommend response ===');
        debugPrint('Response count: ${responseData.length}');
        for (var i = 0; i < responseData.length && i < 10; i++) {
          final rec = responseData[i];
          debugPrint('  [$i] item_id="${rec['item_id']}", rank=${rec['rank']}, score=${rec['similarity_score']}, type=${rec['recommendation_type']}');
        }
        debugPrint('=== END DEBUG response ===');
        
        return _parseRecommendations(responseData, marketplaceItems);
      } else {
        debugPrint('Recommendation API error: ${response.statusCode} - ${response.body}');
        return [];
      }
    } on TimeoutException {
      debugPrint('Recommendation API request timed out');
      return [];
    } on http.ClientException catch (e) {
      debugPrint('Recommendation API network error: $e');
      return [];
    } catch (e) {
      debugPrint('Recommendation API unexpected error: $e');
      return [];
    }
  }

  /// Get items similar to a specific reference item.
  /// 
  /// Returns a list of [Recommendation] objects, or an empty list on error.
  Future<List<Recommendation>> getSimilarItems({
    required String referenceItemId,
    String? userId,
    int topK = 5,
    required List<Item> marketplaceItems,
  }) async {
    debugPrint('RecommendationService.getSimilarItems: referenceItemId=$referenceItemId, marketplaceItems.length=${marketplaceItems.length}');
    try {
      // Convert Flutter Item objects to API marketplace item format
      final marketplaceItemsJson = marketplaceItems
          .map((item) => _itemToApiFormat(item))
          .toList();

      debugPrint('RecommendationService.getSimilarItems: marketplaceItemsJson.length=${marketplaceItemsJson.length}');

      // Build request body
      final requestBody = {
        'reference_item_id': referenceItemId,
        if (userId != null && userId.isNotEmpty) 'user_id': userId,
        'top_k': topK,
        'marketplace_items': marketplaceItemsJson,
      };

      debugPrint('RecommendationService.getSimilarItems: sending request to $baseUrl/similar-items');

      // Send POST request
      final response = await http
          .post(
            Uri.parse('$baseUrl/similar-items'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode(requestBody),
          )
          .timeout(timeout);

      if (response.statusCode == 200) {
        final List<dynamic> responseData = jsonDecode(response.body);
        return _parseRecommendations(responseData, marketplaceItems);
      } else {
        debugPrint('Similar items API error: ${response.statusCode} - ${response.body}');
        return [];
      }
    } on TimeoutException {
      debugPrint('Similar items API request timed out');
      return [];
    } on http.ClientException catch (e) {
      debugPrint('Similar items API network error: $e');
      return [];
    } catch (e) {
      debugPrint('Similar items API unexpected error: $e');
      return [];
    }
  }

  /// Convert a Flutter Item to the API marketplace item format.
  Map<String, dynamic> _itemToApiFormat(Item item) {
    return {
      'id': item.id,
      'title': item.title,
      'description': item.description,
      'category': item.category,
      'course': item.course,
      'year': item.year,
      'condition': item.condition,
      'owner_name': item.ownerName,
      'owner_id': item.ownerId,
      'type': item.type.name, // 'sell', 'swap', or 'free'
      'price': item.price,
      'worth': item.worth,
      'swap_for': item.swapFor,
      'mine': item.mine,
      'status': item.status.name, // 'active', 'given', 'swapped', or 'sold'
    };
  }

  /// Parse API response and map item IDs back to Flutter Item objects.
  List<Recommendation> _parseRecommendations(
    List<dynamic> responseData,
    List<Item> marketplaceItems,
  ) {
    // Create a map of item ID to Item for quick lookup
    final itemMap = {for (var item in marketplaceItems) item.id: item};

    final recommendations = <Recommendation>[];

    for (var recData in responseData) {
      final itemId = recData['item_id'] as String?;
      if (itemId == null) continue;

      final item = itemMap[itemId];
      if (item == null) {
        debugPrint('Warning: Recommended item $itemId not found in marketplace items');
        continue;
      }

      recommendations.add(Recommendation(
        item: item,
        rank: recData['rank'] as int? ?? 0,
        similarityScore: (recData['similarity_score'] as num?)?.toDouble() ?? 0.0,
        recommendationType: recData['recommendation_type'] as String? ?? 'fallback',
      ));
    }

    // Sort by rank to preserve API ordering
    recommendations.sort((a, b) => a.rank.compareTo(b.rank));

    return recommendations;
  }
}

/// Singleton instance of the recommendation service.
final recommendationService = RecommendationService();
