"""
Generate evaluation charts for PASA-AI README.
Uses PASA brand colors from Flutter theme.
"""

import matplotlib.pyplot as plt
import numpy as np

# PASA brand colors from Flutter theme
PASA_TEAL = '#0F5C5A'
PASA_MARIGOLD = '#F2A63B'
PASA_CREAM = '#FBF5E9'
PASA_INK = '#1B2B2A'
PASA_INK_MUTED = '#4A5A59'
PASA_DANGER = '#B3261E'

# Set style for professional academic look
plt.style.use('seaborn-v0_8-whitegrid')

# Data from evaluation results
catalog_sizes = [30, 100, 500, 1000]
gbfs_p5 = [0.5429, 0.5143, 0.7143, 0.8000]
bfs_p5 = [0.6000, 0.5143, 0.4571, 0.4571]
gbfs_ndcg5 = [0.7185, 0.7179, 0.7560, 0.7602]
bfs_ndcg5 = [0.7311, 0.7179, 0.4715, 0.4715]
gbfs_total_time = [0.0011, 0.0068, 0.0640, 0.4598]
bfs_total_time = [0.0008, 0.0035, 0.0430, 0.2708]
nodes = [30, 100, 500, 1000]
edges = [57, 2716, 13608, 54307]

# Chart A: Recommendation Quality Comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

x = np.arange(len(catalog_sizes))
width = 0.35

# Precision@5
bars1 = ax1.bar(x - width/2, gbfs_p5, width, label='GBFS', color=PASA_TEAL, alpha=0.8)
bars2 = ax1.bar(x + width/2, bfs_p5, width, label='BFS', color=PASA_MARIGOLD, alpha=0.8)
ax1.set_xlabel('Catalog Size', fontsize=12, fontweight='bold')
ax1.set_ylabel('Precision@5', fontsize=12, fontweight='bold')
ax1.set_title('Recommendation Quality: Precision@5', fontsize=13, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(catalog_sizes)
ax1.legend(fontsize=11)
ax1.set_ylim(0, 0.9)
ax1.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar in bars1:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.4f}', ha='center', va='bottom', fontsize=9)
for bar in bars2:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.4f}', ha='center', va='bottom', fontsize=9)

# NDCG@5
bars3 = ax2.bar(x - width/2, gbfs_ndcg5, width, label='GBFS', color=PASA_TEAL, alpha=0.8)
bars4 = ax2.bar(x + width/2, bfs_ndcg5, width, label='BFS', color=PASA_MARIGOLD, alpha=0.8)
ax2.set_xlabel('Catalog Size', fontsize=12, fontweight='bold')
ax2.set_ylabel('NDCG@5', fontsize=12, fontweight='bold')
ax2.set_title('Recommendation Quality: NDCG@5', fontsize=13, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(catalog_sizes)
ax2.legend(fontsize=11)
ax2.set_ylim(0, 0.9)
ax2.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar in bars3:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.4f}', ha='center', va='bottom', fontsize=9)
for bar in bars4:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.4f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('assets/evaluation/recommendation_quality.png', dpi=300, bbox_inches='tight')
plt.close()

# Chart B: Execution Time Comparison (logarithmic scale)
fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(catalog_sizes, gbfs_total_time, 'o-', label='GBFS', color=PASA_TEAL, linewidth=2.5, markersize=8)
ax.plot(catalog_sizes, bfs_total_time, 's-', label='BFS', color=PASA_MARIGOLD, linewidth=2.5, markersize=8)
ax.set_xlabel('Catalog Size', fontsize=12, fontweight='bold')
ax.set_ylabel('Total Execution Time (seconds)', fontsize=12, fontweight='bold')
ax.set_title('Execution Time Comparison (Logarithmic Scale)', fontsize=13, fontweight='bold')
ax.legend(fontsize=11)
ax.set_yscale('log')
ax.grid(True, alpha=0.3, which='both')

# Add value labels
for i, (x, y) in enumerate(zip(catalog_sizes, gbfs_total_time)):
    ax.text(x, y, f'{y:.4f}s', ha='center', va='bottom', fontsize=9, color=PASA_TEAL)
for i, (x, y) in enumerate(zip(catalog_sizes, bfs_total_time)):
    ax.text(x, y, f'{y:.4f}s', ha='center', va='top', fontsize=9, color=PASA_MARIGOLD)

plt.tight_layout()
plt.savefig('assets/evaluation/execution_time.png', dpi=300, bbox_inches='tight')
plt.close()

# Chart C: Graph Structure
fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(catalog_sizes))
width = 0.35

# Use secondary y-axis for edges due to scale difference
ax2 = ax.twinx()

bars1 = ax.bar(x - width/2, nodes, width, label='Nodes', color=PASA_TEAL, alpha=0.8)
bars2 = ax2.bar(x + width/2, edges, width, label='Edges', color=PASA_MARIGOLD, alpha=0.8)

ax.set_xlabel('Catalog Size', fontsize=12, fontweight='bold')
ax.set_ylabel('Number of Nodes', fontsize=12, fontweight='bold', color=PASA_TEAL)
ax2.set_ylabel('Number of Edges', fontsize=12, fontweight='bold', color=PASA_MARIGOLD)
ax.set_title('Graph Structure: Nodes and Edges', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(catalog_sizes)

# Combine legends
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=11)

ax.tick_params(axis='y', labelcolor=PASA_TEAL)
ax2.tick_params(axis='y', labelcolor=PASA_MARIGOLD)
ax.grid(axis='y', alpha=0.3)

# Add value labels
for bar in bars1:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
             f'{int(height)}', ha='center', va='bottom', fontsize=9, color=PASA_TEAL)
for bar in bars2:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{int(height)}', ha='center', va='bottom', fontsize=9, color=PASA_MARIGOLD)

plt.tight_layout()
plt.savefig('assets/evaluation/graph_structure.png', dpi=300, bbox_inches='tight')
plt.close()

print("Charts generated successfully with PASA brand colors:")
print("- assets/evaluation/recommendation_quality.png")
print("- assets/evaluation/execution_time.png")
print("- assets/evaluation/graph_structure.png")
