import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:pasa/services/user_history_service.dart';
import 'package:pasa/models/item.dart';

void main() {
  group('UserHistoryService', () {
    late UserHistoryService service;

    setUp(() async {
      SharedPreferences.setMockInitialValues({});
      service = UserHistoryService();
      await service.initialize('test_user_123');
    });

    tearDown(() async {
      await service.clear();
    });

    test('recordSearch ignores empty searches', () async {
      await service.recordSearch('');
      await service.recordSearch('   ');
      expect(service.searchHistory, isEmpty);
    });

    test('recordSearch records a valid search', () async {
      await service.recordSearch('textbooks');
      expect(service.searchHistory.length, 1);
      expect(service.searchHistory[0].query, 'textbooks');
    });

    test('recordSearch deduplicates consecutive searches', () async {
      await service.recordSearch('textbooks');
      await service.recordSearch('textbooks');
      expect(service.searchHistory.length, 1);
    });

    test('recordSearch updates recency on duplicate search', () async {
      await service.recordSearch('textbooks');
      await service.recordSearch('calculators');
      await service.recordSearch('textbooks');
      expect(service.searchHistory.length, 2);
      expect(service.searchHistory[0].query, 'textbooks');
      expect(service.searchHistory[1].query, 'calculators');
    });

    test('recordSearch enforces limit of 10 unique searches', () async {
      for (int i = 0; i < 15; i++) {
        await service.recordSearch('search_$i');
      }
      expect(service.searchHistory.length, 10);
      expect(service.searchHistory[0].query, 'search_14');
      expect(service.searchHistory[9].query, 'search_5');
    });

    test('recordView records a viewed item', () async {
      final item = Item(
        id: 'item_1',
        title: 'Test Item',
        description: 'Test description',
        category: 'Books',
        course: 'BSCS',
        year: '1st year',
        condition: 'Good',
        ownerName: 'Test Owner',
        ownerInfo: 'test@example.com',
        type: ListingType.sell,
      );
      await service.recordView(item);
      expect(service.viewHistory.length, 1);
      expect(service.viewHistory[0].id, 'item_1');
    });

    test('recordView deduplicates consecutive views', () async {
      final item = Item(
        id: 'item_1',
        title: 'Test Item',
        description: 'Test description',
        category: 'Books',
        course: 'BSCS',
        year: '1st year',
        condition: 'Good',
        ownerName: 'Test Owner',
        ownerInfo: 'test@example.com',
        type: ListingType.sell,
      );
      await service.recordView(item);
      await service.recordView(item);
      expect(service.viewHistory.length, 1);
    });

    test('recordView updates recency on duplicate view', () async {
      final item1 = Item(
        id: 'item_1',
        title: 'Test Item 1',
        description: 'Test description 1',
        category: 'Books',
        course: 'BSCS',
        year: '1st year',
        condition: 'Good',
        ownerName: 'Test Owner',
        ownerInfo: 'test@example.com',
        type: ListingType.sell,
      );
      final item2 = Item(
        id: 'item_2',
        title: 'Test Item 2',
        description: 'Test description 2',
        category: 'Books',
        course: 'BSCS',
        year: '1st year',
        condition: 'Good',
        ownerName: 'Test Owner',
        ownerInfo: 'test@example.com',
        type: ListingType.sell,
      );
      await service.recordView(item1);
      await service.recordView(item2);
      await service.recordView(item1);
      expect(service.viewHistory.length, 2);
      expect(service.viewHistory[0].id, 'item_1');
      expect(service.viewHistory[1].id, 'item_2');
    });

    test('recordView enforces limit of 10 unique viewed items', () async {
      for (int i = 0; i < 15; i++) {
        final item = Item(
          id: 'item_$i',
          title: 'Test Item $i',
          description: 'Test description $i',
          category: 'Books',
          course: 'BSCS',
          year: '1st year',
          condition: 'Good',
          ownerName: 'Test Owner',
          ownerInfo: 'test@example.com',
          type: ListingType.sell,
        );
        await service.recordView(item);
      }
      expect(service.viewHistory.length, 10);
      expect(service.viewHistory[0].id, 'item_14');
      expect(service.viewHistory[9].id, 'item_5');
    });

    test('buildInterestProfile includes current search with highest priority', () async {
      await service.recordSearch('textbooks');
      final profile = service.buildInterestProfile(currentSearch: 'calculators');
      expect(profile.startsWith('calculators'), true);
      expect(profile.contains('textbooks'), true);
    });

    test('buildInterestProfile uses history when current search is empty', () async {
      await service.recordSearch('textbooks');
      final profile = service.buildInterestProfile(currentSearch: '');
      expect(profile.contains('textbooks'), true);
    });

    test('buildInterestProfile returns empty string when no history and no current search', () async {
      final profile = service.buildInterestProfile(currentSearch: '');
      expect(profile, isEmpty);
    });

    test('buildInterestProfile weights recent searches more heavily', () async {
      await service.recordSearch('textbooks');
      await service.recordSearch('calculators');
      final profile = service.buildInterestProfile(currentSearch: '');
      // More recent search should appear first (higher influence through position)
      expect(profile.startsWith('calculators'), true);
      expect(profile.contains('textbooks'), true);
    });

    test('getSearchHistoryString returns space-separated searches', () async {
      await service.recordSearch('mouse');
      await service.recordSearch('Jose Rizal');
      final historyString = service.getSearchHistoryString();
      // Newest first: Jose Rizal mouse
      expect(historyString, 'Jose Rizal mouse');
    });

    test('getViewedItemsString returns space-separated item details', () async {
      final item = Item(
        id: 'item_1',
        title: 'Wireless Mouse',
        description: 'Logitech mouse',
        category: 'Electronics',
        course: 'BSCS',
        year: '1st year',
        condition: 'Good',
        ownerName: 'Test Owner',
        ownerInfo: 'test@example.com',
        type: ListingType.sell,
      );
      await service.recordView(item);
      final viewedString = service.getViewedItemsString();
      expect(viewedString.contains('Wireless Mouse'), true);
      expect(viewedString.contains('Logitech mouse'), true);
      expect(viewedString.contains('Electronics'), true);
    });

    test('buildInterestProfile includes viewed item metadata', () async {
      final item = Item(
        id: 'item_1',
        title: 'Calculus Book',
        description: 'Math textbook for engineering',
        category: 'Books',
        course: 'BSCS',
        year: '1st year',
        condition: 'Good',
        ownerName: 'Test Owner',
        ownerInfo: 'test@example.com',
        type: ListingType.sell,
      );
      await service.recordView(item);
      final profile = service.buildInterestProfile(currentSearch: '');
      expect(profile.contains('Calculus Book'), true);
      expect(profile.contains('Math textbook for engineering'), true);
      expect(profile.contains('Books'), true);
    });

    test('clear empties all history', () async {
      await service.recordSearch('textbooks');
      final item = Item(
        id: 'item_1',
        title: 'Test Item',
        description: 'Test description',
        category: 'Books',
        course: 'BSCS',
        year: '1st year',
        condition: 'Good',
        ownerName: 'Test Owner',
        ownerInfo: 'test@example.com',
        type: ListingType.sell,
      );
      await service.recordView(item);
      await service.clear();
      expect(service.searchHistory, isEmpty);
      expect(service.viewHistory, isEmpty);
    });

    test('initialize with different user ID loads separate history', () async {
      await service.recordSearch('textbooks');
      await service.initialize('test_user_456');
      expect(service.searchHistory, isEmpty);
    });

    test('initialize with same user ID preserves history', () async {
      await service.recordSearch('textbooks');
      await service.initialize('test_user_123');
      expect(service.searchHistory.length, 1);
      expect(service.searchHistory[0].query, 'textbooks');
    });

    test('persistence survives service reinitialization', () async {
      await service.recordSearch('textbooks');
      final newService = UserHistoryService();
      await newService.initialize('test_user_123');
      expect(newService.searchHistory.length, 1);
      expect(newService.searchHistory[0].query, 'textbooks');
    });

    test('account separation: different users have separate histories', () async {
      await service.recordSearch('textbooks');
      
      final service2 = UserHistoryService();
      await service2.initialize('test_user_456');
      await service2.recordSearch('calculators');
      
      final service1Again = UserHistoryService();
      await service1Again.initialize('test_user_123');
      
      expect(service1Again.searchHistory.length, 1);
      expect(service1Again.searchHistory[0].query, 'textbooks');
      
      final service2Again = UserHistoryService();
      await service2Again.initialize('test_user_456');
      
      expect(service2Again.searchHistory.length, 1);
      expect(service2Again.searchHistory[0].query, 'calculators');
    });

    test('example scenario: history persists when current search is cleared', () async {
      // 1. Record search: "mouse"
      await service.recordSearch('mouse');
      
      // 2. Record a viewed mouse listing
      final mouseItem = Item(
        id: 'item_1',
        title: 'Wireless Mouse',
        description: 'Logitech wireless mouse with USB receiver',
        category: 'Electronics',
        course: 'BSCS',
        year: '1st year',
        condition: 'Good',
        ownerName: 'Test Owner',
        ownerInfo: 'test@example.com',
        type: ListingType.sell,
      );
      await service.recordView(mouseItem);
      
      // 3. Record search: "Jose Rizal"
      await service.recordSearch('Jose Rizal');
      
      // 4. Clear the current search (simulate empty search bar)
      final currentSearch = '';
      
      // 5. Build the recommendation interest profile
      final profile = service.buildInterestProfile(currentSearch: currentSearch);
      
      // 6. Verify that "mouse", the viewed listing's metadata, and "Jose Rizal" remain in the profile
      expect(profile.contains('mouse'), true, reason: 'Profile should contain "mouse" from search history');
      expect(profile.contains('Jose Rizal'), true, reason: 'Profile should contain "Jose Rizal" from search history');
      expect(profile.contains('Wireless Mouse'), true, reason: 'Profile should contain viewed item title');
      expect(profile.contains('Logitech wireless mouse with USB receiver'), true, reason: 'Profile should contain viewed item description');
      expect(profile.contains('Electronics'), true, reason: 'Profile should contain viewed item category');
    });

    test('regression: clearing search does not erase history', () async {
      // Build up some history
      await service.recordSearch('textbooks');
      final item = Item(
        id: 'item_1',
        title: 'Calculus Book',
        description: 'Math textbook',
        category: 'Books',
        course: 'BSCS',
        year: '1st year',
        condition: 'Good',
        ownerName: 'Test Owner',
        ownerInfo: 'test@example.com',
        type: ListingType.sell,
      );
      await service.recordView(item);
      
      // Build profile with empty current search
      final profileWithEmptySearch = service.buildInterestProfile(currentSearch: '');
      
      // Build profile with a different current search
      final profileWithNewSearch = service.buildInterestProfile(currentSearch: 'laptop');
      
      // Verify history is present in both cases
      expect(profileWithEmptySearch.contains('textbooks'), true);
      expect(profileWithEmptySearch.contains('Calculus Book'), true);
      expect(profileWithNewSearch.contains('textbooks'), true);
      expect(profileWithNewSearch.contains('Calculus Book'), true);
      
      // Verify new search is prioritized in the second case (appears first)
      expect(profileWithNewSearch.startsWith('laptop'), true);
    });

    test('regression: history-based profile is not empty when search is cleared', () async {
      // Build up history
      await service.recordSearch('mouse');
      final item = Item(
        id: 'item_1',
        title: 'Wireless Mouse',
        description: 'Logitech mouse',
        category: 'Electronics',
        course: 'BSCS',
        year: '1st year',
        condition: 'Good',
        ownerName: 'Test Owner',
        ownerInfo: 'test@example.com',
        type: ListingType.sell,
      );
      await service.recordView(item);
      
      // Build profile with empty current search
      final profile = service.buildInterestProfile(currentSearch: '');
      
      // Profile should NOT be empty
      expect(profile.isNotEmpty, true, reason: 'Profile should not be empty when history exists');
      expect(profile.contains('mouse'), true);
      expect(profile.contains('Wireless Mouse'), true);
    });
  });
}
