import 'package:flutter/material.dart';
import '../../core/theme/app_colors.dart';
import '../../models/item.dart';
import '../../shared/widgets/content_width.dart';
import '../../shared/widgets/item_card.dart';
import '../../shared/widgets/type_tag.dart';
import '../../services/auth_service.dart';
import '../../services/chat_service.dart';
import '../../services/items_service.dart';
import '../../services/recommendation_service.dart';
import '../../services/user_history_service.dart';
import '../messages/chat_screen.dart';

void openItemDetails(BuildContext context, Item item) {
  // Record the view in user history
  userHistoryService.recordView(item);
  // Navigate to item details
  Navigator.push(context, MaterialPageRoute(builder: (_) => ItemDetailsScreen(item: item)));
}

/// Used by every heart button, so a failed save always tells the user.
Future<void> toggleSave(BuildContext context, Item item) async {
  final messenger = ScaffoldMessenger.of(context);
  final error = await itemsService.toggleSave(item);
  if (error != null) messenger.showSnackBar(SnackBar(content: Text(error)));
}

class ItemDetailsScreen extends StatefulWidget {
  final Item item;
  const ItemDetailsScreen({super.key, required this.item});

  @override
  State<ItemDetailsScreen> createState() => _ItemDetailsScreenState();
}

class _ItemDetailsScreenState extends State<ItemDetailsScreen> {
  List<Recommendation> _similarItems = [];
  bool _loadingSimilarItems = false;
  String? _similarItemsError;

  @override
  void initState() {
    super.initState();
    _loadSimilarItems();
  }

  Future<void> _loadSimilarItems() async {
    setState(() {
      _loadingSimilarItems = true;
      _similarItemsError = null;
    });

    try {
      final similarItems = await recommendationService.getSimilarItems(
        referenceItemId: widget.item.id,
        userId: authService.profile?.id,
        topK: 5,
        marketplaceItems: itemsService.items,
      );

      if (mounted) {
        setState(() {
          _similarItems = similarItems;
          _loadingSimilarItems = false;
        });
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _similarItemsError = e.toString();
          _loadingSimilarItems = false;
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final container = Theme.of(context).colorScheme.primaryContainer;
    return ListenableBuilder(
      listenable: itemsService,
      builder: (context, _) => Scaffold(
        appBar: AppBar(
          actions: [
            if (!widget.item.mine)
              IconButton(
                tooltip: widget.item.saved ? 'Remove from saved' : 'Save item',
                icon: Icon(widget.item.saved ? Icons.favorite : Icons.favorite_border, color: widget.item.saved ? AppColors.danger : AppColors.ink),
                onPressed: () => toggleSave(context, widget.item),
              ),
          ],
        ),
        body: ContentWidth(
          maxWidth: 720,
          child: ListView(
            padding: const EdgeInsets.fromLTRB(16, 0, 16, 24),
            children: [
              ExcludeSemantics(child: ItemPhoto(widget.item, height: 220, radius: 24, iconSize: 96)),
              const SizedBox(height: 16),
              Semantics(header: true, child: Text(widget.item.title, style: text.headlineSmall?.copyWith(fontWeight: FontWeight.w900))),
              const SizedBox(height: 4),
              Text(widget.item.priceLabel, style: text.titleLarge?.copyWith(fontWeight: FontWeight.w800)),
              const SizedBox(height: 10),
              Wrap(
                spacing: 8,
                runSpacing: 8,
                children: [
                  TypeTag(widget.item),
                  Chip(label: Text(widget.item.condition), backgroundColor: container),
                  Chip(label: Text(widget.item.category), backgroundColor: container),
                  Chip(label: Text('${widget.item.course} ${widget.item.year}'), backgroundColor: container),
                ],
              ),
              const SizedBox(height: 16),
              Text(widget.item.description, style: text.bodyLarge?.copyWith(height: 1.4)),
              if (widget.item.swapFor != null) ...[
                const SizedBox(height: 12),
                Text('Looking for in return', style: text.titleSmall),
                Text(widget.item.swapFor!, style: text.bodyLarge),
              ],
              const SizedBox(height: 20),
              Container(
                padding: const EdgeInsets.all(14),
                decoration: BoxDecoration(color: Colors.white, borderRadius: BorderRadius.circular(16)),
                child: Row(
                  children: [
                    ExcludeSemantics(
                      child: CircleAvatar(
                        backgroundColor: AppColors.marigold,
                        // Owners with no name yet would crash on [0], so show "?" instead.
                        child: Text(widget.item.ownerName.trim().isEmpty ? '?' : widget.item.ownerName.trim()[0].toUpperCase(), style: const TextStyle(fontWeight: FontWeight.w900, color: AppColors.ink)),
                      ),
                    ),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(widget.item.ownerName.trim().isEmpty ? 'Unknown owner' : widget.item.ownerName, style: text.titleMedium?.copyWith(color: AppColors.ink)),
                          Text(widget.item.ownerInfo, style: text.bodySmall?.copyWith(color: AppColors.inkMuted)),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 32),
              // Similar Items Section
              _buildSimilarItemsSection(context, text),
            ],
          ),
        ),
        bottomNavigationBar: SafeArea(
          child: Padding(
            padding: const EdgeInsets.fromLTRB(16, 8, 16, 12),
            child: _Actions(item: widget.item),
          ),
        ),
      ),
    );
  }

  Widget _buildSimilarItemsSection(BuildContext context, TextTheme text) {
    if (_loadingSimilarItems) {
      return const Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text('Similar Items', style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
          SizedBox(height: 12),
          Center(child: CircularProgressIndicator()),
        ],
      );
    }

    if (_similarItemsError != null) {
      return const SizedBox.shrink(); // Hide section on error
    }

    if (_similarItems.isEmpty) {
      return const SizedBox.shrink(); // Hide section if no similar items
    }

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text('Similar Items', style: text.titleLarge?.copyWith(fontWeight: FontWeight.bold)),
        const SizedBox(height: 12),
        SizedBox(
          height: 200,
          child: ListView.builder(
            scrollDirection: Axis.horizontal,
            itemCount: _similarItems.length,
            itemBuilder: (context, index) {
              final rec = _similarItems[index];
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

class _Actions extends StatefulWidget {
  final Item item;
  const _Actions({required this.item});

  @override
  State<_Actions> createState() => _ActionsState();
}

class _ActionsState extends State<_Actions> {
  bool _busy = false;

  Item get item => widget.item;

  /// Asks how the item was passed on, starting with the choice that matches its type.
  Future<void> _markPassedOn() async {
    var picked = switch (item.type) {
      ListingType.free => ItemStatus.given,
      ListingType.swap => ItemStatus.swapped,
      ListingType.sell => ItemStatus.sold,
    };
    final status = await showDialog<ItemStatus>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setDialogState) => AlertDialog(
          title: const Text('How was it passed on?'),
          content: RadioGroup<ItemStatus>(
            groupValue: picked,
            onChanged: (v) => setDialogState(() => picked = v ?? picked),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                for (final s in [ItemStatus.given, ItemStatus.swapped, ItemStatus.sold])
                  RadioListTile<ItemStatus>(value: s, title: Text(s.label), contentPadding: EdgeInsets.zero),
              ],
            ),
          ),
          actions: [
            TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Cancel')),
            FilledButton(onPressed: () => Navigator.pop(ctx, picked), child: const Text('Mark as passed on')),
          ],
        ),
      ),
    );
    if (status == null || !mounted) return;
    await _setStatus(status);
  }

  Future<void> _setStatus(ItemStatus status) async {
    setState(() => _busy = true);
    final error = await itemsService.markItem(item, status);
    if (!mounted) return;
    setState(() => _busy = false);
    if (error != null) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(error)));
  }

  Future<void> _delete() async {
    final sure = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Delete this item?'),
        content: const Text("It will be removed for everyone, with its photo. This can't be undone."),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Cancel')),
          FilledButton(onPressed: () => Navigator.pop(ctx, true), child: const Text('Delete')),
        ],
      ),
    );
    if (sure != true || !mounted) return;
    setState(() => _busy = true);
    final error = await itemsService.deleteItem(item);
    if (!mounted) return;
    setState(() => _busy = false);
    final messenger = ScaffoldMessenger.of(context);
    if (error != null) {
      messenger.showSnackBar(SnackBar(content: Text(error)));
      return;
    }
    Navigator.pop(context);
    messenger.showSnackBar(const SnackBar(content: Text('Item deleted.')));
  }

  @override
  Widget build(BuildContext context) {
    if (_busy) return const Center(heightFactor: 1.5, child: CircularProgressIndicator());
    if (item.mine) {
      if (item.status != ItemStatus.active) {
        return Row(
          children: [
            Expanded(child: Text('Passed on: ${item.status.label}', style: Theme.of(context).textTheme.titleMedium)),
            // In case it was marked by mistake. Expanded because the theme makes buttons full width.
            Expanded(
              child: OutlinedButton(onPressed: () => _setStatus(ItemStatus.active), child: const Text('Move back to active')),
            ),
          ],
        );
      }
      return Row(
        children: [
          Expanded(
            child: OutlinedButton(onPressed: _delete, child: const Text('Delete')),
          ),
          const SizedBox(width: 12),
          Expanded(
            flex: 2,
            child: FilledButton(
              onPressed: _markPassedOn,
              child: const Text('Mark as passed on'),
            ),
          ),
        ],
      );
    }
    return Row(
      children: [
        Expanded(
          child: OutlinedButton(
            onPressed: () => ScaffoldMessenger.of(context).showSnackBar(
              const SnackBar(content: Text('Reporting is not implemented yet in this prototype.')),
            ),
            child: const Text('Report'),
          ),
        ),
        const SizedBox(width: 12),
        Expanded(
          flex: 2,
          child: FilledButton.icon(
            onPressed: () {
              chatService.openChat(item);
              Navigator.push(context, MaterialPageRoute(builder: (_) => ChatScreen(item: item)));
            },
            icon: const Icon(Icons.chat_bubble_outline),
            label: const Text('Message owner'),
          ),
        ),
      ],
    );
  }
}