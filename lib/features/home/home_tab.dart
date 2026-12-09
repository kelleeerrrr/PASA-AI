import 'dart:async';
import 'package:flutter/material.dart';

import '../../core/constants/app_constants.dart';
import '../../core/theme/app_colors.dart';
import '../../models/item.dart';
import '../../shared/widgets/choice_chip_row.dart';
import '../../shared/widgets/content_width.dart';
import '../../shared/widgets/empty_state.dart';
import '../../shared/widgets/item_card.dart';
import '../../shared/widgets/page_header.dart';
import '../../services/auth_service.dart';
import '../../services/items_service.dart';
import '../../services/recommendation_service.dart';
import '../../services/user_history_service.dart';
import '../listings/item_details_screen.dart';

class HomeTab extends StatefulWidget {
  const HomeTab({super.key});
  @override
  State<HomeTab> createState() => _HomeTabState();
}

class _HomeTabState extends State<HomeTab> {
  String _query = '';
  int _category = 0;
  int _type = 0;
  String? _course;
  int _year = 0;

  // Recommendation state
  List<Recommendation> _recommendations = [];
  bool _recommendationsLoading = false;
  String? _recommendationsError;
  Timer? _debounceTimer;
  int _pendingRecommendationRequestId = 0;

  static const _typeFilters = <ListingType?>[null, ListingType.free, ListingType.swap, ListingType.sell];
  static const _chipPadding = EdgeInsets.symmetric(horizontal: 16);

  /// Items from the user's own course and year level are listed first.
  int _relevance(Item i) =>
      (i.course == authService.course || i.course == allCourses ? 2 : 0) + (i.year == authService.year ? 1 : 0);

  int _byRelevanceThenNewest(Item a, Item b) {
    final byRelevance = _relevance(b) - _relevance(a);
    if (byRelevance != 0) return byRelevance;
    final aTime = a.createdAt, bTime = b.createdAt;
    return (aTime == null || bTime == null) ? 0 : bTime.compareTo(aTime);
  }

  Future<void> _refresh() async {
    final ok = await itemsService.load();
    if (!ok && mounted) {
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(itemsService.loadError)));
    }
  }

  String _greeting() {
    final first = authService.name.trim().split(RegExp(r'\s+')).first;
    return first.isEmpty ? 'Hi there' : 'Hi, $first';
  }

  @override
  void initState() {
    super.initState();
    // Listen for item service changes to reload recommendations
    itemsService.addListener(_onItemsChanged);
    // Listen for auth service changes to reload recommendations when profile loads
    authService.addListener(_onAuthChanged);
    // Listen for user history changes to reload recommendations
    userHistoryService.addListener(_onHistoryChanged);
    // Initialize user history service and load recommendations after
    _initializeAndLoad();
  }

  Future<void> _initializeAndLoad() async {
    // Initialize user history service first
    await _initializeUserHistory();
    // Load recommendations when items are available
    if (itemsService.state == LoadState.ready) {
      _loadRecommendations();
    }
  }

  Future<void> _initializeUserHistory() async {
    if (authService.loggedIn && authService.profile?.id != null) {
      await userHistoryService.initialize(authService.profile!.id);
    }
  }

  @override
  void dispose() {
    _debounceTimer?.cancel();
    itemsService.removeListener(_onItemsChanged);
    authService.removeListener(_onAuthChanged);
    userHistoryService.removeListener(_onHistoryChanged);
    super.dispose();
  }

  void _onItemsChanged() {
    debugPrint('_onItemsChanged: state=${itemsService.state}, itemsCount=${itemsService.items.length}, mounted=$mounted');
    if (itemsService.state == LoadState.ready && mounted) {
      _loadRecommendations();
    } else {
      debugPrint('_onItemsChanged: skipping (state not ready or not mounted)');
    }
  }

  void _onAuthChanged() {
    debugPrint('_onAuthChanged: state=${itemsService.state}, itemsCount=${itemsService.items.length}, mounted=$mounted');
    // Initialize or clear user history based on auth state
    if (authService.loggedIn && authService.profile?.id != null) {
      userHistoryService.initialize(authService.profile!.id);
    } else {
      userHistoryService.clear();
    }
    // Reload recommendations when profile data becomes available
    // Only load if items are ready to avoid sending empty marketplace_items
    if (mounted && itemsService.state == LoadState.ready) {
      _loadRecommendations();
    } else {
      debugPrint('_onAuthChanged: skipping (not mounted or state not ready)');
    }
  }

  void _onHistoryChanged() {
    debugPrint('_onHistoryChanged: reloading recommendations due to history change');
    if (mounted && itemsService.state == LoadState.ready) {
      _loadRecommendations();
    }
  }

  Future<void> _loadRecommendations() async {
    debugPrint('_loadRecommendations: state=${itemsService.state}, itemsCount=${itemsService.items.length}, query=$_query');

    // Skip if marketplace items are not loaded yet
    if (itemsService.state != LoadState.ready) {
      debugPrint('_loadRecommendations: skipping (state not ready)');
      return;
    }

    // Skip if there are no marketplace items to send
    if (itemsService.items.isEmpty) {
      debugPrint('_loadRecommendations: skipping (items empty)');
      return;
    }

    // Increment request ID for deduplication
    final currentRequestId = ++_pendingRecommendationRequestId;
    debugPrint('_loadRecommendations: request ID=$currentRequestId');

    final currentQuery = _query.trim();
    final currentCourse = authService.course;
    final currentYear = authService.year;

    // Build combined interest profile from history and current search
    final userInterest = userHistoryService.buildInterestProfile(currentSearch: currentQuery);
    final searchHistory = userHistoryService.getSearchHistoryString();
    final viewedItems = userHistoryService.getViewedItemsString();
    
    debugPrint('_loadRecommendations: currentSearch="$currentQuery"');
    debugPrint('_loadRecommendations: searchHistory="${userHistoryService.searchHistory.map((s) => s.query).toList()}"');
    debugPrint('_loadRecommendations: viewHistory="${userHistoryService.viewHistory.map((v) => v.title).toList()}"');
    debugPrint('_loadRecommendations: userInterest="$userInterest"');
    debugPrint('_loadRecommendations: searchHistoryString="$searchHistory"');
    debugPrint('_loadRecommendations: viewedItemsString="$viewedItems"');

    // Always load recommendations - even with no history, show general recommendations
    setState(() {
      _recommendationsLoading = true;
      _recommendationsError = null;
    });

    try {
      debugPrint('_loadRecommendations: calling RecommendationService with ${itemsService.items.length} items');
      final savedItems = _getSavedItemsRecords();
      final viewedItemsStructured = _getViewedItemsStructured();
      final searchHistoryStructured = _getSearchHistoryStructured();
      
      final recommendations = await recommendationService.getRecommendations(
        userInterest: userInterest,
        searchHistory: searchHistory.isNotEmpty ? searchHistory : null,
        viewedItems: viewedItems.isNotEmpty ? viewedItems : null,
        savedItems: savedItems.isNotEmpty ? savedItems : null,
        viewedItemsStructured: viewedItemsStructured.isNotEmpty ? viewedItemsStructured : null,
        searchHistoryStructured: searchHistoryStructured.isNotEmpty ? searchHistoryStructured : null,
        userId: authService.profile?.id,
        userCourse: currentCourse.isNotEmpty ? currentCourse : null,
        userYear: currentYear.isNotEmpty ? currentYear : null,
        topK: 5,
        marketplaceItems: itemsService.items,
      );

      // Only update if this is still the most recent request
      if (mounted && currentRequestId == _pendingRecommendationRequestId) {
        setState(() {
          _recommendations = recommendations;
          _recommendationsLoading = false;
        });
        debugPrint('_loadRecommendations: request ID=$currentRequestId completed successfully');
      } else {
        debugPrint('_loadRecommendations: request ID=$currentRequestId ignored (superseded by newer request)');
      }
    } catch (e) {
      debugPrint('_loadRecommendations: error - $e');
      // Only update error state if this is still the most recent request
      if (mounted && currentRequestId == _pendingRecommendationRequestId) {
        setState(() {
          _recommendationsError = 'Could not load recommendations';
          _recommendationsLoading = false;
        });
      }
    }
  }

  void _onQueryChanged(String value) {
    setState(() => _query = value);
    // Debounce recommendation requests for live filtering
    _debounceTimer?.cancel();
    _debounceTimer = Timer(const Duration(milliseconds: 500), () {
      if (mounted) _loadRecommendations();
    });
  }

  void _onSearchSubmitted(String value) {
    final trimmed = value.trim();
    if (trimmed.isEmpty) return;
    
    // Record the search in history
    userHistoryService.recordSearch(trimmed);
    
    // Refresh recommendations with updated history
    _loadRecommendations();
  }

  List<Map<String, dynamic>> _getSavedItemsRecords() {
    // Build saved items as structured records with deduplication
    final savedItems = itemsService.savedItems;
    final viewedIds = userHistoryService.viewHistory.map((v) => v.id).toSet();
    
    // Deduplicate: if item is both saved and viewed, keep saved (stronger signal)
    final dedupedSaved = savedItems.where((item) => !viewedIds.contains(item.id));
    
    return dedupedSaved.map((item) => {
      'id': item.id,
      'title': item.title,
      'description': item.description,
      'category': item.category,
      'course': item.course,
      'year': item.year,
      'type': item.type.name,
    }).toList();
  }

  List<Map<String, dynamic>> _getViewedItemsStructured() {
    // Build viewed items as structured records
    final viewedRecords = userHistoryService.viewHistory.map((viewed) => {
      'id': viewed.id,
      'title': viewed.title,
      'description': viewed.description,
      'category': viewed.category,
      'course': viewed.course,
      'year': viewed.year,
    }).toList();
    
    debugPrint('=== DEBUG: _getViewedItemsStructured ===');
    debugPrint('Total viewed records: ${viewedRecords.length}');
    for (var i = 0; i < viewedRecords.length; i++) {
      debugPrint('  [$i] id=${viewedRecords[i]['id']}, title="${viewedRecords[i]['title']}", category="${viewedRecords[i]['category']}"');
    }
    
    return viewedRecords;
  }

  List<Map<String, dynamic>> _getSearchHistoryStructured() {
    // Build search history as structured records
    final searchRecords = userHistoryService.searchHistory.map((search) => {
      'query': search.query,
    }).toList();
    
    debugPrint('=== DEBUG: _getSearchHistoryStructured ===');
    debugPrint('Total search records: ${searchRecords.length}');
    for (var i = 0; i < searchRecords.length; i++) {
      debugPrint('  [$i] query="${searchRecords[i]['query']}"');
    }
    
    return searchRecords;
  }

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final items = itemsService.browse(
      query: _query,
      category: _category == 0 ? null : categories[_category - 1],
      type: _typeFilters[_type],
      course: _course,
      year: _year == 0 ? null : years[_year - 1],
    )..sort(_byRelevanceThenNewest);

    return ContentWidth(
      child: RefreshIndicator(
        onRefresh: _refresh,
        child: CustomScrollView(
          // Lets pull to refresh work even when the list is too short to scroll.
          physics: const AlwaysScrollableScrollPhysics(),
          slivers: [
            SliverToBoxAdapter(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  PageHeader(title: _greeting(), subtitle: 'What does your semester need?'),
                  Padding(
                    padding: const EdgeInsets.all(16),
                    child: TextField(
                      textInputAction: TextInputAction.search,
                      onChanged: _onQueryChanged,
                      onSubmitted: _onSearchSubmitted,
                      decoration: const InputDecoration(
                        labelText: 'Search items',
                        hintText: 'Textbooks, uniforms, calculators',
                        prefixIcon: Icon(Icons.search),
                      ),
                    ),
                  ),
                  _RecommendationSection(
                    recommendations: _recommendations,
                    loading: _recommendationsLoading,
                    error: _recommendationsError,
                  ),
                  _FilterLabel('Category'),
                  ChoiceChipRow(
                    labels: ['All', ...categories],
                    selected: _category,
                    onSelected: (i) => setState(() => _category = i),
                    padding: _chipPadding,
                  ),
                  _FilterLabel('Type'),
                  ChoiceChipRow(
                    labels: const ['Any', 'Free', 'For swap', 'For sale'],
                    selected: _type,
                    onSelected: (i) => setState(() => _type = i),
                    padding: _chipPadding,
                  ),
                  _FilterLabel('Year level'),
                  ChoiceChipRow(
                    labels: ['Any year', ...years],
                    selected: _year,
                    onSelected: (i) => setState(() => _year = i),
                    padding: _chipPadding,
                  ),
                  Padding(
                    padding: const EdgeInsets.fromLTRB(16, 12, 16, 0),
                    child: DropdownButtonFormField<String?>(
                      initialValue: _course,
                      decoration: const InputDecoration(labelText: 'Course'),
                      items: [
                        const DropdownMenuItem(value: null, child: Text('Any course')),
                        for (final c in courses) DropdownMenuItem(value: c, child: Text(c)),
                      ],
                      onChanged: (v) => setState(() => _course = v),
                    ),
                  ),
                  Padding(
                    padding: const EdgeInsets.fromLTRB(16, 20, 16, 8),
                    child: Row(
                      children: [
                        Expanded(
                          child: Semantics(
                            header: true,
                            child: Text('Matched to ${authService.course} ${authService.year} first', style: text.titleMedium),
                          ),
                        ),
                        Text('${items.length} items', style: text.bodySmall?.copyWith(color: AppColors.inkMuted)),
                      ],
                    ),
                  ),
                ],
              ),
            ),
            if (items.isEmpty)
              SliverFillRemaining(hasScrollBody: false, child: _emptyOrStatus())
            else
              SliverPadding(
                padding: const EdgeInsets.fromLTRB(16, 0, 16, 104),
                sliver: SliverGrid.builder(
                  gridDelegate: itemGridDelegate(context),
                  itemCount: items.length,
                  itemBuilder: (ctx, i) => ItemCard(
                    item: items[i],
                    onTap: () => openItemDetails(ctx, items[i]),
                    onToggleSave: () => toggleSave(ctx, items[i]),
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }

  /// What to show when the grid is empty: still loading, failed, nothing posted, or filtered out.
  Widget _emptyOrStatus() {
    final nothingPosted = itemsService.browse().isEmpty;
    if (nothingPosted && itemsService.state == LoadState.loading) {
      return const Center(child: CircularProgressIndicator());
    }
    if (nothingPosted && itemsService.state == LoadState.failed) {
      return Column(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          EmptyState(Icons.cloud_off, itemsService.loadError),
          FilledButton(onPressed: itemsService.load, child: const Text('Retry')),
        ],
      );
    }
    if (nothingPosted) return const EmptyState(Icons.inventory_2_outlined, 'No items yet. Be the first to post one.');
    return const EmptyState(Icons.search_off, 'Nothing matches. Try another filter or post your own item.');
  }
}

class _FilterLabel extends StatelessWidget {
  final String label;
  const _FilterLabel(this.label);

  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.fromLTRB(16, 4, 16, 4),
    child: Text(label, style: Theme.of(context).textTheme.labelLarge?.copyWith(color: AppColors.inkMuted)),
  );
}

class _RecommendationSection extends StatelessWidget {
  final List<Recommendation> recommendations;
  final bool loading;
  final String? error;

  const _RecommendationSection({
    required this.recommendations,
    required this.loading,
    this.error,
  });

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;

    // Don't.show anything if not loading, no recommendations, and no error
    if (!loading && recommendations.isEmpty && error == null) {
      return const SizedBox.shrink();
    }

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 16, 16, 8),
          child: Row(
            children: [
              Icon(Icons.auto_awesome, size: 20, color: AppColors.marigold),
              const SizedBox(width: 8),
              Text(
                'Recommended for You',
                style: text.titleMedium?.copyWith(fontWeight: FontWeight.w600),
              ),
            ],
          ),
        ),
        if (loading)
          const Padding(
            padding: EdgeInsets.all(16),
            child: Center(child: CircularProgressIndicator()),
          )
        else if (error != null)
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
            child: Text(
              error!,
              style: text.bodySmall?.copyWith(color: Colors.red),
            ),
          )
        else if (recommendations.isEmpty)
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
            child: Text(
              'No recommendations available yet.',
              style: text.bodySmall?.copyWith(color: AppColors.inkMuted),
            ),
          )
        else
          SizedBox(
            height: 220,
            child: ListView.builder(
              scrollDirection: Axis.horizontal,
              padding: const EdgeInsets.symmetric(horizontal: 16),
              itemCount: recommendations.length,
              itemBuilder: (context, index) {
                final rec = recommendations[index];
                return Padding(
                  padding: const EdgeInsets.only(right: 12),
                  child: SizedBox(
                    width: 160,
                    child: ItemCard(
                      item: rec.item,
                      onTap: () => openItemDetails(context, rec.item),
                      onToggleSave: () => toggleSave(context, rec.item),
                      photoHeight: 120,
                    ),
                  ),
                );
              },
            ),
          ),
      ],
    );
  }
}
