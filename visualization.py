import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

class HousePriceVisualizer:
    """
    Comprehensive visualization module for house price analysis
    """
    
    def __init__(self):
        # Set style for better-looking plots
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        # Create output directory for plots
        if not os.path.exists('plots'):
            os.makedirs('plots')
    
    def load_data(self, file_path):
        """Load the dataset"""
        try:
            df = pd.read_csv(file_path)
            print(f"Data loaded: {df.shape}")
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def plot_price_distribution(self, df, save_plot=True):
        """Plot price distribution"""
        plt.figure(figsize=(12, 6))
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Histogram
        ax1.hist(df['price'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.set_title('House Price Distribution', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Price ($)', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.grid(True, alpha=0.3)
        
        # Box plot
        ax2.boxplot(df['price'], patch_artist=True, boxprops=dict(facecolor='lightgreen'))
        ax2.set_title('House Price Box Plot', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Price ($)', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plot:
            plt.savefig('plots/price_distribution.png', dpi=300, bbox_inches='tight')
            print("Price distribution plot saved to plots/price_distribution.png")
        
        plt.show()
    
    def plot_correlation_matrix(self, df, save_plot=True):
        """Plot correlation matrix heatmap"""
        # Calculate correlation matrix
        corr_matrix = df.corr()
        
        plt.figure(figsize=(12, 10))
        
        # Create mask for upper triangle
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        # Create heatmap
        sns.heatmap(corr_matrix, 
                   mask=mask,
                   annot=True, 
                   cmap='coolwarm', 
                   center=0,
                   square=True,
                   fmt='.2f',
                   cbar_kws={"shrink": .8})
        
        plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        
        if save_plot:
            plt.savefig('plots/correlation_matrix.png', dpi=300, bbox_inches='tight')
            print("Correlation matrix saved to plots/correlation_matrix.png")
        
        plt.show()
    
    def plot_feature_vs_price(self, df, save_plot=True):
        """Plot individual features vs price"""
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        feature_cols = [col for col in numerical_cols if col != 'price']
        
        n_features = len(feature_cols)
        n_cols = 3
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        axes = axes.flatten() if n_features > 1 else [axes]
        
        for i, col in enumerate(feature_cols):
            if i < len(axes):
                # Scatter plot
                axes[i].scatter(df[col], df['price'], alpha=0.6, color='steelblue')
                axes[i].set_xlabel(col.replace('_', ' ').title(), fontsize=10)
                axes[i].set_ylabel('Price ($)', fontsize=10)
                axes[i].set_title(f'{col.replace("_", " ").title()} vs Price', fontsize=12, fontweight='bold')
                axes[i].grid(True, alpha=0.3)
                
                # Add trend line
                z = np.polyfit(df[col], df['price'], 1)
                p = np.poly1d(z)
                axes[i].plot(df[col], p(df[col]), "r--", alpha=0.8)
        
        # Hide empty subplots
        for i in range(n_features, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_plot:
            plt.savefig('plots/feature_vs_price.png', dpi=300, bbox_inches='tight')
            print("Feature vs price plots saved to plots/feature_vs_price.png")
        
        plt.show()
    
    def plot_price_trends(self, df, save_plot=True):
        """Plot price trends and patterns"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Price by number of bedrooms
        if 'bedrooms' in df.columns:
            bedroom_avg = df.groupby('bedrooms')['price'].mean()
            axes[0, 0].bar(bedroom_avg.index, bedroom_avg.values, color='lightcoral')
            axes[0, 0].set_title('Average Price by Number of Bedrooms', fontweight='bold')
            axes[0, 0].set_xlabel('Number of Bedrooms')
            axes[0, 0].set_ylabel('Average Price ($)')
            axes[0, 0].grid(True, alpha=0.3)
        
        # Price by number of bathrooms
        if 'bathrooms' in df.columns:
            bathroom_avg = df.groupby('bathrooms')['price'].mean()
            axes[0, 1].bar(bathroom_avg.index, bathroom_avg.values, color='lightgreen')
            axes[0, 1].set_title('Average Price by Number of Bathrooms', fontweight='bold')
            axes[0, 1].set_xlabel('Number of Bathrooms')
            axes[0, 1].set_ylabel('Average Price ($)')
            axes[0, 1].grid(True, alpha=0.3)
        
        # Price by age
        if 'age' in df.columns:
            age_bins = pd.cut(df['age'], bins=10)
            age_avg = df.groupby(age_bins)['price'].mean()
            axes[1, 0].plot(range(len(age_avg)), age_avg.values, marker='o', color='purple')
            axes[1, 0].set_title('Average Price by House Age', fontweight='bold')
            axes[1, 0].set_xlabel('Age Bins')
            axes[1, 0].set_ylabel('Average Price ($)')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Price by square footage
        if 'square_feet' in df.columns:
            sqft_bins = pd.cut(df['square_feet'], bins=10)
            sqft_avg = df.groupby(sqft_bins)['price'].mean()
            axes[1, 1].plot(range(len(sqft_avg)), sqft_avg.values, marker='s', color='orange')
            axes[1, 1].set_title('Average Price by Square Footage', fontweight='bold')
            axes[1, 1].set_xlabel('Square Footage Bins')
            axes[1, 1].set_ylabel('Average Price ($)')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plot:
            plt.savefig('plots/price_trends.png', dpi=300, bbox_inches='tight')
            print("Price trends plot saved to plots/price_trends.png")
        
        plt.show()
    
    def plot_interactive_3d(self, df, save_plot=True):
        """Create interactive 3D plot using Plotly"""
        if 'square_feet' in df.columns and 'bedrooms' in df.columns:
            fig = px.scatter_3d(df, 
                               x='square_feet', 
                               y='bedrooms', 
                               z='price',
                               color='price',
                               size='price',
                               hover_data=['bathrooms', 'age'],
                               title='3D House Price Analysis')
            
            fig.update_layout(
                title_x=0.5,
                title_font_size=20,
                scene=dict(
                    xaxis_title='Square Feet',
                    yaxis_title='Bedrooms',
                    zaxis_title='Price ($)'
                )
            )
            
            if save_plot:
                fig.write_html('plots/interactive_3d_plot.html')
                print("Interactive 3D plot saved to plots/interactive_3d_plot.html")
            
            fig.show()
    
    def plot_feature_importance(self, feature_importance, feature_names, save_plot=True):
        """Plot feature importance"""
        # Sort features by importance
        sorted_idx = np.argsort(feature_importance)
        pos = np.arange(sorted_idx.shape[0]) + .5
        
        plt.figure(figsize=(10, 8))
        plt.barh(pos, feature_importance[sorted_idx], color='lightblue')
        plt.yticks(pos, np.array(feature_names)[sorted_idx])
        plt.xlabel('Feature Importance')
        plt.title('Feature Importance for House Price Prediction', fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plot:
            plt.savefig('plots/feature_importance.png', dpi=300, bbox_inches='tight')
            print("Feature importance plot saved to plots/feature_importance.png")
        
        plt.show()
    
    def plot_model_performance(self, y_true, y_pred, save_plot=True):
        """Plot model performance metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Actual vs Predicted
        axes[0, 0].scatter(y_true, y_pred, alpha=0.6, color='blue')
        axes[0, 0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        axes[0, 0].set_xlabel('Actual Price')
        axes[0, 0].set_ylabel('Predicted Price')
        axes[0, 0].set_title('Actual vs Predicted Prices')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Residuals
        residuals = y_true - y_pred
        axes[0, 1].scatter(y_pred, residuals, alpha=0.6, color='green')
        axes[0, 1].axhline(y=0, color='r', linestyle='--')
        axes[0, 1].set_xlabel('Predicted Price')
        axes[0, 1].set_ylabel('Residuals')
        axes[0, 1].set_title('Residual Plot')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Residuals distribution
        axes[1, 0].hist(residuals, bins=30, alpha=0.7, color='orange', edgecolor='black')
        axes[1, 0].set_xlabel('Residuals')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Residuals Distribution')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title('Q-Q Plot of Residuals')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plot:
            plt.savefig('plots/model_performance.png', dpi=300, bbox_inches='tight')
            print("Model performance plot saved to plots/model_performance.png")
        
        plt.show()
    
    def create_dashboard(self, df, save_plot=True):
        """Create a comprehensive dashboard"""
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Price Distribution', 'Price vs Square Feet',
                          'Price vs Bedrooms', 'Price vs Age',
                          'Correlation Heatmap', 'Price Trends'),
            specs=[[{"type": "histogram"}, {"type": "scatter"}],
                   [{"type": "bar"}, {"type": "scatter"}],
                   [{"type": "heatmap"}, {"type": "scatter"}]]
        )
        
        # Price distribution
        fig.add_trace(go.Histogram(x=df['price'], name='Price Distribution'), row=1, col=1)
        
        # Price vs Square Feet
        fig.add_trace(go.Scatter(x=df['square_feet'], y=df['price'], 
                                mode='markers', name='Price vs SqFt'), row=1, col=2)
        
        # Price vs Bedrooms
        bedroom_avg = df.groupby('bedrooms')['price'].mean()
        fig.add_trace(go.Bar(x=bedroom_avg.index, y=bedroom_avg.values, 
                            name='Price vs Bedrooms'), row=2, col=1)
        
        # Price vs Age
        fig.add_trace(go.Scatter(x=df['age'], y=df['price'], 
                                mode='markers', name='Price vs Age'), row=2, col=2)
        
        # Correlation heatmap
        corr_matrix = df.corr()
        fig.add_trace(go.Heatmap(z=corr_matrix.values, 
                                x=corr_matrix.columns, 
                                y=corr_matrix.columns,
                                colorscale='RdBu'), row=3, col=1)
        
        # Price trends
        fig.add_trace(go.Scatter(x=df.index, y=df['price'], 
                                mode='lines', name='Price Trends'), row=3, col=2)
        
        fig.update_layout(height=1200, title_text="House Price Analysis Dashboard")
        
        if save_plot:
            fig.write_html('plots/dashboard.html')
            print("Interactive dashboard saved to plots/dashboard.html")
        
        fig.show()
    
    def generate_all_plots(self, df):
        """Generate all visualization plots"""
        print("Generating comprehensive visualizations...")
        
        # Basic plots
        self.plot_price_distribution(df)
        self.plot_correlation_matrix(df)
        self.plot_feature_vs_price(df)
        self.plot_price_trends(df)
        
        # Interactive plots
        self.plot_interactive_3d(df)
        self.create_dashboard(df)
        
        print("\nAll visualizations completed and saved to 'plots' directory!")

def main():
    """Main function to run visualizations"""
    visualizer = HousePriceVisualizer()
    
    # Load data
    df = visualizer.load_data('data/house_prices_cleaned.csv')
    
    if df is not None:
        # Generate all plots
        visualizer.generate_all_plots(df)

if __name__ == "__main__":
    main()

