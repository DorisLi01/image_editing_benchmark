"""
Result visualization script for image editing benchmark.

Generates:
- Comparison bar charts for each metric
- Radar plot for multi-dimensional comparison
- Ranking table
- Visual comparison grid (optional)

Usage:
    python visualize_results.py --results_dir results_comprehensive --output_dir visualizations
"""
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Circle, RegularPolygon
from matplotlib.path import Path as MplPath
from matplotlib.projections.polar import PolarAxes
from matplotlib.projections import register_projection
from matplotlib.spines import Spine
from matplotlib.transforms import Affine2D

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


def radar_factory(num_vars, frame='circle'):
    """Create a radar chart with `num_vars` axes."""
    theta = np.linspace(0, 2 * np.pi, num_vars, endpoint=False)

    class RadarAxes(PolarAxes):
        name = 'radar'

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.set_theta_zero_location('N')

        def fill(self, *args, closed=True, **kwargs):
            return super().fill(closed=closed, *args, **kwargs)

        def plot(self, *args, **kwargs):
            lines = super().plot(*args, **kwargs)
            for line in lines:
                self._close_line(line)

        def _close_line(self, line):
            x, y = line.get_data()
            if x[0] != x[-1]:
                x = np.concatenate((x, [x[0]]))
                y = np.concatenate((y, [y[0]]))
                line.set_data(x, y)

        def set_varlabels(self, labels):
            self.set_thetagrids(np.degrees(theta), labels)

        def _gen_axes_patch(self):
            return Circle((0.5, 0.5), 0.5)

    register_projection(RadarAxes)
    return theta


def create_bar_chart(df, metric, title, ylabel, output_path, lower_is_better=False):
    """Create bar chart for a single metric."""
    plt.figure(figsize=(14, 8))

    # Sort by metric
    df_sorted = df.sort_values(metric, ascending=lower_is_better)

    # Create bars
    bars = plt.bar(range(len(df_sorted)), df_sorted[metric], color='steelblue', alpha=0.8)

    # Color best models
    if lower_is_better:
        bars[0].set_color('green')
        bars[-1].set_color('red')
    else:
        bars[-1].set_color('green')
        bars[0].set_color('red')

    # Labels
    plt.xlabel('Model', fontsize=12, fontweight='bold')
    plt.ylabel(ylabel, fontsize=12, fontweight='bold')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xticks(range(len(df_sorted)), df_sorted['model'], rotation=45, ha='right')

    # Add value labels on bars
    for i, (idx, row) in enumerate(df_sorted.iterrows()):
        plt.text(i, row[metric], f'{row[metric]:.3f}',
                ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def create_radar_plot(df, output_path, top_n=8):
    """Create radar plot comparing top models across all metrics."""
    # Select top N models by overall score
    if 'overall_score' in df.columns:
        df_top = df.nlargest(top_n, 'overall_score')
    else:
        df_top = df.head(top_n)

    # Normalize metrics to 0-1 scale
    metrics = {
        'LPIPS': ('lpips_mean', True),  # lower is better
        'SSIM': ('ssim_mean', False),   # higher is better
        'CLIP Sim': ('clip_directional_sim_mean', False),
        'Speed': ('inference_time_mean', True)
    }

    normalized_data = []
    for _, row in df_top.iterrows():
        scores = []
        for label, (col, lower_better) in metrics.items():
            val = row[col]
            max_val = df[col].max()
            min_val = df[col].min()

            # Normalize to 0-1
            if max_val == min_val:
                norm = 0.5
            else:
                norm = (val - min_val) / (max_val - min_val)

            # Invert if lower is better
            if lower_better:
                norm = 1 - norm

            scores.append(norm)
        normalized_data.append(scores)

    # Create radar chart
    labels = list(metrics.keys())
    num_vars = len(labels)

    theta = radar_factory(num_vars, frame='polygon')

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='radar'))
    fig.subplots_adjust(top=0.9, bottom=0.1)

    colors = plt.cm.tab10(np.linspace(0, 1, len(df_top)))

    for i, (model_name, data) in enumerate(zip(df_top['model'], normalized_data)):
        data_closed = data + [data[0]]  # Close the polygon
        ax.plot(theta, data_closed, 'o-', linewidth=2, label=model_name, color=colors[i])
        ax.fill(theta, data_closed, alpha=0.15, color=colors[i])

    ax.set_varlabels(labels)
    ax.set_ylim(0, 1)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
    plt.title('Multi-Metric Comparison (Normalized)',
              size=14, fontweight='bold', y=1.08)

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def create_ranking_table(df, output_path):
    """Create formatted ranking table."""
    # Normalize metrics
    df_rank = df.copy()

    # Lower is better
    for col in ['lpips_mean', 'inference_time_mean']:
        if col in df_rank.columns:
            df_rank[f'{col}_score'] = 1 - (df_rank[col] / df_rank[col].max())

    # Higher is better
    for col in ['ssim_mean', 'clip_directional_sim_mean']:
        if col in df_rank.columns:
            df_rank[f'{col}_score'] = df_rank[col] / df_rank[col].max()

    # Overall score
    df_rank['overall_score'] = (
        0.3 * df_rank.get('lpips_mean_score', 0) +
        0.3 * df_rank.get('ssim_mean_score', 0) +
        0.3 * df_rank.get('clip_directional_sim_mean_score', 0) +
        0.1 * df_rank.get('inference_time_mean_score', 0)
    )

    df_rank = df_rank.sort_values('overall_score', ascending=False)

    # Create table
    with open(output_path, 'w') as f:
        f.write("="*100 + "\n")
        f.write("MODEL RANKING TABLE\n")
        f.write("="*100 + "\n\n")

        f.write(f"{'Rank':<6}{'Model':<25}{'Overall':<12}{'LPIPS':<12}{'SSIM':<12}{'CLIP':<12}{'Time(s)':<12}\n")
        f.write("-"*100 + "\n")

        for rank, (_, row) in enumerate(df_rank.iterrows(), 1):
            f.write(f"{rank:<6}{row['model']:<25}"
                   f"{row['overall_score']:<12.4f}"
                   f"{row.get('lpips_mean', 0):<12.4f}"
                   f"{row.get('ssim_mean', 0):<12.4f}"
                   f"{row.get('clip_directional_sim_mean', 0):<12.4f}"
                   f"{row.get('inference_time_mean', 0):<12.2f}\n")

        f.write("="*100 + "\n")
        f.write("\nMetric Explanations:\n")
        f.write("  - LPIPS (Lower is better): Perceptual similarity, measures background preservation\n")
        f.write("  - SSIM (Higher is better): Structural similarity, measures structure preservation\n")
        f.write("  - CLIP (Higher is better): Directional similarity, measures edit-text alignment\n")
        f.write("  - Time: Average inference time per image in seconds\n")
        f.write("  - Overall: Weighted score (30% LPIPS + 30% SSIM + 30% CLIP + 10% Speed)\n")


def create_comparison_heatmap(df, output_path):
    """Create heatmap of normalized metrics."""
    # Select metrics for heatmap
    metric_cols = ['lpips_mean', 'ssim_mean', 'clip_directional_sim_mean', 'inference_time_mean']
    available_cols = [c for c in metric_cols if c in df.columns]

    if not available_cols:
        print("Warning: No metrics available for heatmap")
        return

    # Create normalized data
    data = df[['model'] + available_cols].copy()
    data = data.set_index('model')

    # Normalize each column to 0-1
    data_norm = data.copy()
    for col in available_cols:
        if col in ['lpips_mean', 'inference_time_mean']:
            # Lower is better - invert
            data_norm[col] = 1 - (data[col] / data[col].max())
        else:
            # Higher is better
            data_norm[col] = data[col] / data[col].max()

    # Rename columns for display
    col_names = {
        'lpips_mean': 'LPIPS↓',
        'ssim_mean': 'SSIM↑',
        'clip_directional_sim_mean': 'CLIP Sim↑',
        'inference_time_mean': 'Speed↑'
    }
    data_norm = data_norm.rename(columns=col_names)

    # Create heatmap
    plt.figure(figsize=(10, len(df) * 0.5 + 2))
    sns.heatmap(data_norm, annot=True, fmt='.3f', cmap='RdYlGn',
                cbar_kws={'label': 'Normalized Score'},
                vmin=0, vmax=1, linewidths=0.5)

    plt.title('Normalized Performance Heatmap\n(Green=Better, Red=Worse)',
              fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('Metrics', fontsize=12, fontweight='bold')
    plt.ylabel('Models', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def visualize_results(results_dir, output_dir):
    """
    Generate all visualizations from results directory.

    Args:
        results_dir: Directory containing comparison.csv
        output_dir: Directory to save visualizations
    """
    results_dir = Path(results_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)

    # Load comparison data
    comparison_path = results_dir / 'comparison.csv'
    if not comparison_path.exists():
        print(f"Error: {comparison_path} not found")
        return

    df = pd.read_csv(comparison_path)
    print(f"\nLoaded results for {len(df)} models")

    # 1. Bar charts for each metric
    print("\n1. Creating bar charts...")

    if 'lpips_mean' in df.columns:
        create_bar_chart(df, 'lpips_mean',
                        'LPIPS Comparison (Lower is Better)',
                        'LPIPS Score',
                        output_dir / 'lpips_comparison.png',
                        lower_is_better=True)
        print("   ✓ LPIPS bar chart")

    if 'ssim_mean' in df.columns:
        create_bar_chart(df, 'ssim_mean',
                        'SSIM Comparison (Higher is Better)',
                        'SSIM Score',
                        output_dir / 'ssim_comparison.png',
                        lower_is_better=False)
        print("   ✓ SSIM bar chart")

    if 'clip_directional_sim_mean' in df.columns:
        create_bar_chart(df, 'clip_directional_sim_mean',
                        'CLIP Directional Similarity (Higher is Better)',
                        'CLIP Similarity',
                        output_dir / 'clip_comparison.png',
                        lower_is_better=False)
        print("   ✓ CLIP similarity bar chart")

    if 'inference_time_mean' in df.columns:
        create_bar_chart(df, 'inference_time_mean',
                        'Inference Time Comparison (Lower is Better)',
                        'Time (seconds)',
                        output_dir / 'time_comparison.png',
                        lower_is_better=True)
        print("   ✓ Inference time bar chart")

    # 2. Radar plot
    print("\n2. Creating radar plot...")
    create_radar_plot(df, output_dir / 'radar_comparison.png')
    print("   ✓ Radar plot")

    # 3. Heatmap
    print("\n3. Creating heatmap...")
    create_comparison_heatmap(df, output_dir / 'heatmap_comparison.png')
    print("   ✓ Heatmap")

    # 4. Ranking table
    print("\n4. Creating ranking table...")
    create_ranking_table(df, output_dir / 'ranking_table.txt')
    print("   ✓ Ranking table")

    # 5. Summary statistics
    print("\n5. Creating summary...")
    summary_path = output_dir / 'summary.txt'
    with open(summary_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("BENCHMARK SUMMARY\n")
        f.write("="*80 + "\n\n")

        f.write(f"Total Models Evaluated: {len(df)}\n")
        f.write(f"Total Images: {df['num_images'].iloc[0] if 'num_images' in df.columns else 'N/A'}\n\n")

        f.write("Best Performers:\n")
        f.write("-"*80 + "\n")

        if 'lpips_mean' in df.columns:
            best_lpips = df.loc[df['lpips_mean'].idxmin()]
            f.write(f"  Best LPIPS (background preservation): {best_lpips['model']} ({best_lpips['lpips_mean']:.4f})\n")

        if 'ssim_mean' in df.columns:
            best_ssim = df.loc[df['ssim_mean'].idxmax()]
            f.write(f"  Best SSIM (structure preservation): {best_ssim['model']} ({best_ssim['ssim_mean']:.4f})\n")

        if 'clip_directional_sim_mean' in df.columns:
            best_clip = df.loc[df['clip_directional_sim_mean'].idxmax()]
            f.write(f"  Best CLIP (edit alignment): {best_clip['model']} ({best_clip['clip_directional_sim_mean']:.4f})\n")

        if 'inference_time_mean' in df.columns:
            fastest = df.loc[df['inference_time_mean'].idxmin()]
            f.write(f"  Fastest: {fastest['model']} ({fastest['inference_time_mean']:.2f}s)\n")

    print("   ✓ Summary statistics")

    print("\n" + "="*80)
    print("VISUALIZATION COMPLETE!")
    print("="*80)
    print(f"\nAll visualizations saved to: {output_dir}")
    print("\nGenerated files:")
    print(f"  - lpips_comparison.png")
    print(f"  - ssim_comparison.png")
    print(f"  - clip_comparison.png")
    print(f"  - time_comparison.png")
    print(f"  - radar_comparison.png")
    print(f"  - heatmap_comparison.png")
    print(f"  - ranking_table.txt")
    print(f"  - summary.txt")


def main():
    parser = argparse.ArgumentParser(description='Visualize Image Editing Benchmark Results')
    parser.add_argument('--results_dir', type=str, required=True,
                        help='Directory containing comparison.csv')
    parser.add_argument('--output_dir', type=str, default='visualizations',
                        help='Directory to save visualizations')

    args = parser.parse_args()

    visualize_results(args.results_dir, args.output_dir)


if __name__ == '__main__':
    main()
