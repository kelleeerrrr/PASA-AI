import 'dart:async';
import 'dart:convert';
import 'dart:math';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:supabase_flutter/supabase_flutter.dart';
import '../core/constants/app_constants.dart';
import '../models/item.dart';
import 'auth_service.dart';

enum LoadState { loading, ready, failed }

/// Listings, saved items and profile counts, from Supabase.
class ItemsService extends ChangeNotifier {
  // Fetch the owner with each item so cards can show who posted it.
  // Name the owner_id link: saved_items also joins items to profiles, and
  // without it Supabase can't tell which one we mean and refuses (PGRST201).
  static const _select = '*, owner:profiles!items_owner_id_fkey(full_name, course, year_level, campus)';

  List<Item> items = [];
  LoadState state = LoadState.loading;
  /// Why the last load failed, worded for the user.
  String loadError = '';
  String? _loadedFor;

  SupabaseClient get _db => Supabase.instance.client;
  String? get _userId => _db.auth.currentUser?.id;

  /// Call once after authService.start().
  void start() {
    // Reload when someone logs in, and clear the list when they log out.
    authService.addListener(_onAuthChanged);
    _onAuthChanged();
  }

  void _onAuthChanged() {
    final uid = authService.loggedIn ? _userId : null;
    if (uid == _loadedFor) return;
    if (uid == null) {
      _loadedFor = null;
      items = [];
      state = LoadState.loading;
      notifyListeners();
      return;
    }
    load();
  }

  /// Returns false when loading failed, so pull to refresh can say so.
  Future<bool> load() async {
    final uid = _userId;
    if (uid == null) return true;
    _loadedFor = uid;
    state = LoadState.loading;
    notifyListeners();
    try {
      final results = await Future.wait([
        _db.from('items').select(_select).eq('status', 'active').order('created_at', ascending: false).limit(500),
        _db.from('saved_items').select('item_id').eq('user_id', uid),
        // All of the user's own items, including given, swapped and sold, for the profile tab.
        _db.from('items').select(_select).eq('owner_id', uid).order('created_at', ascending: false),
      ]);
      // Skip if the user logged out or switched accounts while this was loading.
      if (_userId != uid) return true;
      final saved = {for (final r in results[1]) r['item_id'] as String};
      // The user's active items come back in both lists; keep one copy of each.
      final byId = <String, Item>{
        for (final r in [...results[0], ...results[2]])
          r['id'] as String: Item.fromMap(r, currentUserId: uid, saved: saved.contains(r['id'])),
      };
      
      // Load and merge sample listings
      final sampleItems = await _loadSampleListings();
      for (final item in sampleItems) {
        byId[item.id] = item;
      }
      
      items = byId.values.toList();
      state = LoadState.ready;
      notifyListeners();
      return true;
    } catch (e) {
      _log('Loading items', e);
      loadError = isNetworkError(e)
          ? "Couldn't load items. Check your internet and try again."
          : 'Something went wrong loading items. Please try again.';
      state = LoadState.failed;
      notifyListeners();
      return false;
    }
  }

  List<Item> browse({String query = '', String? category, ListingType? type, String? course, String? year}) {
    final q = query.trim().toLowerCase();
    // Older items may store the course in a different case, so "bsit" should match "BSIT".
    final c = course?.toLowerCase();
    return items
        .where((i) =>
            i.status == ItemStatus.active &&
            (category == null || i.category == category) &&
            (type == null || i.type == type) &&
            // Items for all courses show under every course.
            (c == null || i.course.toLowerCase() == c || i.course == allCourses) &&
            (year == null || i.year == year) &&
            (q.isEmpty || i.title.toLowerCase().contains(q) || i.description.toLowerCase().contains(q)))
        .toList();
  }

  /// Items keep only the photo's storage path, so moving to a new Supabase
  /// project doesn't break old photos. This turns it into a link to load.
  String? photoLink(Item i) {
    final path = i.photoUrl;
    if (path == null || path.isEmpty) return null;
    if (path.startsWith('http')) return path;
    return _db.storage.from('item-photos').getPublicUrl(path);
  }

  List<Item> get savedItems => items.where((i) => i.saved && i.status == ItemStatus.active).toList();
  List<Item> myItems(ItemStatus s) => items.where((i) => i.mine && i.status == s).toList();

  /// Load sample listings from local JSON file.
  /// These are merged with Supabase listings but never uploaded to the database.
  Future<List<Item>> _loadSampleListings() async {
    try {
      final String jsonString = await rootBundle.loadString('assets/sample_listings.json');
      final List<dynamic> jsonData = jsonDecode(jsonString);
      
      return jsonData.map((json) {
        // Convert JSON to Item, marking as sample to prevent DB operations
        return Item(
          id: json['id'] as String,
          title: json['title'] as String,
          description: json['description'] as String,
          category: json['category'] as String,
          course: json['course'] as String,
          year: json['year'] as String,
          condition: json['condition'] as String,
          ownerName: json['owner_name'] as String,
          ownerInfo: '${json['course'] ?? ''} ${json['year'] ?? ''}',
          ownerId: null, // No real owner ID to prevent DB operations
          photoUrl: null,
          type: _parseListingType(json['type'] as String),
          price: (json['price'] as num).toDouble(),
          worth: (json['worth'] as num).toDouble(),
          swapFor: json['swap_for'] as String?,
          mine: false, // Never marked as mine for current user
          status: ItemStatus.active,
          saved: false, // Never saved to prevent DB operations
        );
      }).toList();
    } catch (e) {
      debugPrint('Failed to load sample listings: $e');
      return [];
    }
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
  /// My items that were given away, swapped or sold.
  List<Item> get passedOnItems => items.where((i) => i.mine && i.status != ItemStatus.active).toList();
  int get passedOnCount => items.where((i) => i.mine && i.status != ItemStatus.active).length;
  // Uses the estimated value, or the price when no estimated value was given.
  double get estimatedValueKept => items
      .where((i) => i.mine && i.status != ItemStatus.active)
      .fold(0.0, (sum, i) => sum + (i.worth > 0 ? i.worth : i.price));

  /// Saves a new item, with an optional photo. Returns a message to show, or null when it worked.
  /// The photo goes up first, so a failure never leaves an item pointing at a missing photo.
  Future<String?> postItem(Item draft, {Uint8List? photo, String? photoName}) async {
    final uid = _userId;
    if (uid == null) return _loggedOut;
    // Made here so the photo can be stored under the item's id before the item exists.
    final id = _newId();
    String? path;
    if (photo != null) {
      path = '$uid/$id/1.jpg';
      try {
        await _db.storage.from('item-photos').uploadBinary(
              path,
              photo,
              // The picker can keep a PNG as PNG; tell storage the real type so it displays right.
              fileOptions: FileOptions(contentType: (photoName ?? '').toLowerCase().endsWith('.png') ? 'image/png' : 'image/jpeg'),
            );
      } catch (e) {
        _log('Uploading photo', e);
        return isNetworkError(e)
            ? "Couldn't upload the photo. Check your internet and try again."
            : 'Something went wrong uploading the photo. Please try again.';
      }
    }
    try {
      final row = await _db
          .from('items')
          .insert({...draft.toMap(), 'id': id, 'owner_id': uid, 'photo_url': path})
          .select(_select)
          .single();
      items.insert(0, Item.fromMap(row, currentUserId: uid));
      notifyListeners();
      return null;
    } catch (e) {
      _log('Posting item', e);
      if (path != null) await _removePhoto(path);
      return isNetworkError(e)
          ? "Couldn't post the item. Check your internet and try again."
          : 'Something went wrong posting the item. Please try again.';
    }
  }

  Future<void> _removePhoto(String path) async {
    try {
      await _db.storage.from('item-photos').remove([path]);
    } catch (e) {
      // Not fatal: no item points to this photo, so nobody will see it.
      _log('Removing photo $path', e);
    }
  }

  /// Flips the heart right away so it feels instant, and flips it back if saving fails.
  /// Returns a message to show, or null when it worked.
  Future<String?> toggleSave(Item i) async {
    final uid = _userId;
    if (uid == null) return _loggedOut;
    
    // Prevent saving sample items (their IDs are not valid UUIDs for Supabase)
    if (i.id.startsWith('sample_')) {
      i.saved = !i.saved;
      notifyListeners();
      return 'Sample items cannot be saved to the database';
    }
    
    i.saved = !i.saved;
    notifyListeners();
    try {
      final table = _db.from('saved_items');
      if (i.saved) {
        // Ignore duplicates so a quick double tap doesn't fail.
        await table.upsert({'user_id': uid, 'item_id': i.id}, ignoreDuplicates: true);
      } else {
        await table.delete().eq('user_id', uid).eq('item_id', i.id);
      }
      return null;
    } catch (e) {
      _log('Saving item', e);
      i.saved = !i.saved;
      notifyListeners();
      return _say(e, 'update your saved items');
    }
  }

  /// Returns a message to show, or null when it worked.
  Future<String?> markItem(Item i, ItemStatus s) async {
    try {
      await _db.from('items').update({'status': s.name}).eq('id', i.id);
    } catch (e) {
      _log('Updating item', e);
      return _say(e, 'update the item');
    }
    i.status = s;
    notifyListeners();
    return null;
  }

  /// Returns a message to show, or null when it worked.
  Future<String?> deleteItem(Item i) async {
    try {
      await _db.from('items').delete().eq('id', i.id);
    } catch (e) {
      _log('Deleting item', e);
      return _say(e, 'delete the item');
    }
    // The item goes first, so it disappears for everyone even if the photo can't be removed.
    final path = i.photoUrl;
    if (path != null && path.isNotEmpty && !path.startsWith('http')) await _removePhoto(path);
    items.remove(i);
    notifyListeners();
    return null;
  }
}

// The login can expire while the app is open.
const _loggedOut = "You're logged out. Log in again and try.";

/// True when the request never reached Supabase, like no internet or a timeout.
/// Errors that Supabase itself sends back (bad data, permissions) are not network errors.
bool isNetworkError(Object e) {
  if (e is TimeoutException || e is AuthRetryableFetchException) return true;
  if (e is PostgrestException || e is StorageException || e is AuthException) return false;
  final text = e.toString();
  return text.contains('SocketException') ||
      text.contains('ClientException') ||
      text.contains('Failed host lookup') ||
      text.contains('Connection');
}

String _say(Object e, String what) => isNetworkError(e)
    ? "Couldn't $what. Check your internet and try again."
    : "Couldn't $what. Something went wrong, please try again.";

/// Logs everything Supabase says, so the real cause shows in the flutter run output.
void _log(String what, Object e) {
  final details = switch (e) {
    PostgrestException(:final message, :final code, :final details, :final hint) =>
      'PostgrestException message=$message code=$code details=$details hint=$hint',
    StorageException(:final message, :final statusCode, :final error) =>
      'StorageException message=$message status=$statusCode error=$error',
    _ => '${e.runtimeType}: $e',
  };
  debugPrint('$what failed: $details');
}

/// A random id in the same format the database uses (UUID v4).
String _newId() {
  final rnd = Random.secure();
  final b = List<int>.generate(16, (_) => rnd.nextInt(256));
  b[6] = (b[6] & 0x0f) | 0x40;
  b[8] = (b[8] & 0x3f) | 0x80;
  final h = b.map((x) => x.toRadixString(16).padLeft(2, '0')).join();
  return '${h.substring(0, 8)}-${h.substring(8, 12)}-${h.substring(12, 16)}-${h.substring(16, 20)}-${h.substring(20)}';
}

final itemsService = ItemsService();
