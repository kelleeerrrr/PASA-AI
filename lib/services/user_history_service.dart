import 'dart:convert';
import 'package:flutter/foundation.dart';
import 'package:shared_preferences/shared_preferences.dart';
import '../models/item.dart';

/// Represents a viewed item with its metadata.
class ViewedItem {
  final String id;
  final String title;
  final String description;
  final String category;
  final String course;
  final String year;
  final DateTime viewedAt;

  ViewedItem({
    required this.id,
    required this.title,
    required this.description,
    required this.category,
    required this.course,
    required this.year,
    required this.viewedAt,
  });

  Map<String, dynamic> toMap() {
    return {
      'id': id,
      'title': title,
      'description': description,
      'category': category,
      'course': course,
      'year': year,
      'viewedAt': viewedAt.toIso8601String(),
    };
  }

  factory ViewedItem.fromMap(Map<String, dynamic> map) {
    return ViewedItem(
      id: map['id'] as String,
      title: map['title'] as String,
      description: map['description'] as String,
      category: map['category'] as String,
      course: map['course'] as String,
      year: map['year'] as String,
      viewedAt: DateTime.parse(map['viewedAt'] as String),
    );
  }
}

/// Represents a search query with its timestamp.
class SearchQuery {
  final String query;
  final DateTime searchedAt;

  SearchQuery({
    required this.query,
    required this.searchedAt,
  });

  Map<String, dynamic> toMap() {
    return {
      'query': query,
      'searchedAt': searchedAt.toIso8601String(),
    };
  }

  factory SearchQuery.fromMap(Map<String, dynamic> map) {
    return SearchQuery(
      query: map['query'] as String,
      searchedAt: DateTime.parse(map['searchedAt'] as String),
    );
  }
}

/// Service for managing user search and view history.
/// History is persisted per-user and cleared on logout/account switch.
class UserHistoryService extends ChangeNotifier {
  static const int _maxSearchHistory = 10;
  static const int _maxViewHistory = 10;
  static const String _searchHistoryKey = 'search_history';
  static const String _viewHistoryKey = 'view_history';

  SharedPreferences? _prefs;
  String? _currentUserId;
  List<SearchQuery> _searchHistory = [];
  List<ViewedItem> _viewHistory = [];

  List<SearchQuery> get searchHistory => List.unmodifiable(_searchHistory);
  List<ViewedItem> get viewHistory => List.unmodifiable(_viewHistory);

  /// Initialize the service with a user ID.
  /// Call this when user logs in or on app startup.
  Future<void> initialize(String userId) async {
    if (_currentUserId == userId) return;
    
    _currentUserId = userId;
    _prefs = await SharedPreferences.getInstance();
    _searchHistory.clear();
    _viewHistory.clear();
    await _loadHistory();
    notifyListeners();
  }

  /// Clear all history and reset the service.
  /// Call this when user logs out or switches accounts.
  Future<void> clear() async {
    _currentUserId = null;
    _searchHistory.clear();
    _viewHistory.clear();
    await _saveHistory();
    notifyListeners();
  }

  /// Record a search query.
  /// Ignores empty or whitespace-only queries.
  /// Deduplicates consecutive identical searches.
  /// Maintains limit of 10 unique searches.
  Future<void> recordSearch(String query) async {
    final trimmed = query.trim();
    if (trimmed.isEmpty) return;

    // Remove if already exists (to update recency)
    _searchHistory.removeWhere((s) => s.query == trimmed);

    // Add to front (newest first)
    _searchHistory.insert(0, SearchQuery(
      query: trimmed,
      searchedAt: DateTime.now(),
    ));

    // Enforce limit
    if (_searchHistory.length > _maxSearchHistory) {
      _searchHistory = _searchHistory.sublist(0, _maxSearchHistory);
    }

    // Notify listeners immediately so UI reacts to history change
    notifyListeners();
    // Persist asynchronously (don't await to avoid blocking UI)
    _saveHistory();
  }

  /// Record a viewed item.
  /// Deduplicates consecutive identical views.
  /// Updates recency when an item is viewed again.
  /// Maintains limit of 10 unique viewed items.
  Future<void> recordView(Item item) async {
    // Remove if already exists (to update recency)
    _viewHistory.removeWhere((v) => v.id == item.id);

    // Add to front (newest first)
    _viewHistory.insert(0, ViewedItem(
      id: item.id,
      title: item.title,
      description: item.description,
      category: item.category,
      course: item.course,
      year: item.year,
      viewedAt: DateTime.now(),
    ));

    // Enforce limit
    if (_viewHistory.length > _maxViewHistory) {
      _viewHistory = _viewHistory.sublist(0, _maxViewHistory);
    }

    // Notify listeners immediately so UI reacts to history change
    notifyListeners();
    // Persist asynchronously (don't await to avoid blocking UI)
    _saveHistory();
  }

  /// Build a combined interest profile from search and view history.
  /// More recent searches and views receive greater influence through ordering.
  /// Returns an empty string if no history exists.
  String buildInterestProfile({String? currentSearch}) {
    final parts = <String>[];

    // Current search gets highest priority (if provided)
    // Position it first for maximum influence
    if (currentSearch != null && currentSearch.trim().isNotEmpty) {
      parts.add(currentSearch.trim());
    }

    // Recent searches (newest first) - contribute additional context
    for (int i = 0; i < _searchHistory.length; i++) {
      final search = _searchHistory[i];
      parts.add(search.query);
    }

    // Recent viewed items (newest first) - include title, description, category
    for (int i = 0; i < _viewHistory.length; i++) {
      final viewed = _viewHistory[i];
      parts.add('${viewed.title} ${viewed.description} ${viewed.category}');
    }

    return parts.join(' ');
  }

  /// Get search history as a space-separated string for the API.
  String getSearchHistoryString() {
    return _searchHistory.map((s) => s.query).join(' ');
  }

  /// Get viewed items as a space-separated string for the API.
  String getViewedItemsString() {
    return _viewHistory.map((v) => '${v.title} ${v.description} ${v.category}').join(' ');
  }

  Future<void> _loadHistory() async {
    if (_prefs == null || _currentUserId == null) return;

    final searchKey = '$_searchHistoryKey$_currentUserId';
    final viewKey = '$_viewHistoryKey$_currentUserId';

    final searchJson = _prefs!.getString(searchKey);
    final viewJson = _prefs!.getString(viewKey);

    if (searchJson != null) {
      try {
        final List<dynamic> decoded = jsonDecode(searchJson);
        _searchHistory = decoded
            .map((m) => SearchQuery.fromMap(m as Map<String, dynamic>))
            .toList();
      } catch (e) {
        debugPrint('Error loading search history: $e');
        _searchHistory = [];
      }
    }

    if (viewJson != null) {
      try {
        final List<dynamic> decoded = jsonDecode(viewJson);
        _viewHistory = decoded
            .map((m) => ViewedItem.fromMap(m as Map<String, dynamic>))
            .toList();
      } catch (e) {
        debugPrint('Error loading view history: $e');
        _viewHistory = [];
      }
    }
  }

  Future<void> _saveHistory() async {
    if (_prefs == null || _currentUserId == null) return;

    final searchKey = '$_searchHistoryKey$_currentUserId';
    final viewKey = '$_viewHistoryKey$_currentUserId';

    final searchJson = jsonEncode(_searchHistory.map((s) => s.toMap()).toList());
    final viewJson = jsonEncode(_viewHistory.map((v) => v.toMap()).toList());

    await _prefs!.setString(searchKey, searchJson);
    await _prefs!.setString(viewKey, viewJson);
  }
}

/// Extension to repeat strings.
extension StringExtension on String {
  String repeat(int times) {
    return List.filled(times, this).join(' ');
  }
}

/// Singleton instance of the user history service.
final userHistoryService = UserHistoryService();
