import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.figure import Figure

class Visualizer:
    def __init__(self):
        # Use a modern style
        plt.style.use('dark_background')
        sns.set_theme(style="darkgrid")
        
    def create_distribution_plot(self, data, column, title):
        fig = Figure(figsize=(6, 4), dpi=100)
        ax = fig.add_subplot(111)
        sns.histplot(data=data, x=column, kde=True, ax=ax, color='#3498db')
        ax.set_title(title, fontsize=14, pad=10)
        ax.set_xlabel(column)
        ax.set_ylabel('Frequency')
        fig.tight_layout()
        return fig

    def create_correlation_heatmap(self, corr_matrix):
        fig = Figure(figsize=(8, 6), dpi=100)
        ax = fig.add_subplot(111)
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", ax=ax, cbar=True)
        ax.set_title('Correlation Heatmap', fontsize=14, pad=10)
        fig.tight_layout()
        return fig

    def create_elbow_plot(self, wcss):
        fig = Figure(figsize=(6, 4), dpi=100)
        ax = fig.add_subplot(111)
        k_values = range(1, len(wcss) + 1)
        ax.plot(k_values, wcss, marker='o', linestyle='-', color='#e74c3c', linewidth=2)
        ax.set_title('Elbow Method For Optimal k', fontsize=14, pad=10)
        ax.set_xlabel('Number of Clusters (k)')
        ax.set_ylabel('WCSS')
        ax.set_xticks(k_values)
        ax.grid(True, linestyle='--', alpha=0.6)
        fig.tight_layout()
        return fig

    def create_cluster_plot(self, df, features, labels, centroids):
        fig = Figure(figsize=(8, 6), dpi=100)
        ax = fig.add_subplot(111)
        
        # We assume features are at least 2D. If more, we plot first two
        f1, f2 = features[0], features[1]
        
        scatter = ax.scatter(df[f1], df[f2], c=labels, cmap='viridis', alpha=0.7, edgecolors='w', s=50)
        
        # Plot centroids
        if centroids is not None:
            # centroids might be higher dimensional. We pick first two columns
            ax.scatter(centroids[:, 0], centroids[:, 1], s=200, c='red', marker='X', label='Centroids', edgecolors='black')
            ax.legend()
            
        ax.set_title('Customer Segments', fontsize=14, pad=10)
        ax.set_xlabel(f1)
        ax.set_ylabel(f2)
        
        # Add colorbar
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label('Cluster')
        
        fig.tight_layout()
        return fig
