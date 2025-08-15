#!/usr/bin/env python3
"""
House Price Prediction Demo
==========================

This script demonstrates how to use the house price prediction project
step by step with detailed explanations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Import our custom modules
from data_download import download_kaggle_dataset, create_synthetic_dataset
from data_cleaning import DataCleaner
from linear_regression_model import HousePricePredictor
from visualization import HousePriceVisualizer

def print_section(title):
    """Print a formatted section header"""
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)

def demo_data_acquisition():
    """Demonstrate data acquisition"""
    print_section("1. DATA ACQUISITION")
    
    print("Attempting to download house price dataset...")
    success = download_kaggle_dataset()
    
    if not success:
        print("Download failed. Creating synthetic dataset for demonstration...")
        create_synthetic_dataset()
    
    # Load the dataset
    df = pd.read_csv('data/house_prices.csv')
    print(f"Dataset loaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    print("\nFirst 5 rows:")
    print(df.head())
    
    print("\nDataset summary:")
    print(df.describe())
    
    return df

def demo_data_cleaning(df):
    """Demonstrate data cleaning and feature engineering"""
    print_section("2. DATA CLEANING & FEATURE ENGINEERING")
    
    print("Creating DataCleaner instance...")
    cleaner = DataCleaner()
    
    print("Running complete data cleaning pipeline...")
    df_scaled, df_unscaled = cleaner.clean_dataset(df)
    
    print(f"\nCleaning completed!")
    print(f"Original features: {len(df.columns)}")
    print(f"New features: {len(df_unscaled.columns)}")
    print(f"Additional features created: {len(df_unscaled.columns) - len(df.columns)}")
    
    print("\nNew features created:")
    new_features = [col for col in df_unscaled.columns if col not in df.columns]
    for i, feature in enumerate(new_features, 1):
        print(f"{i}. {feature}")
    
    print("\nCleaned dataset sample:")
    print(df_unscaled.head())
    
    return df_unscaled

def demo_visualization(df):
    """Demonstrate data visualization"""
    print_section("3. DATA VISUALIZATION")
    
    print("Creating HousePriceVisualizer instance...")
    visualizer = HousePriceVisualizer()
    
    print("Generating comprehensive visualizations...")
    
    # Price distribution
    print("1. Creating price distribution plots...")
    visualizer.plot_price_distribution(df)
    
    # Correlation matrix
    print("2. Creating correlation matrix...")
    visualizer.plot_correlation_matrix(df)
    
    # Feature vs price relationships
    print("3. Creating feature vs price plots...")
    visualizer.plot_feature_vs_price(df)
    
    # Price trends
    print("4. Creating price trends analysis...")
    visualizer.plot_price_trends(df)
    
    # Interactive 3D plot
    print("5. Creating interactive 3D visualization...")
    visualizer.plot_interactive_3d(df)
    
    print("\nAll visualizations completed and saved to 'plots' directory!")
    
    return visualizer

def demo_model_training(df):
    """Demonstrate model training"""
    print_section("4. MODEL TRAINING")
    
    print("Creating HousePricePredictor instance...")
    predictor = HousePricePredictor()
    
    print("Running comprehensive model analysis...")
    results, feature_importance = predictor.comprehensive_analysis(df)
    
    print("\nModel Performance Summary:")
    print("-" * 50)
    
    for model_name, result in results.items():
        print(f"\n{model_name}:")
        print(f"  Test R² Score: {result['test_r2']:.4f}")
        print(f"  Test RMSE: ${result['test_rmse']:,.2f}")
        print(f"  Test MAE: ${result['test_mae']:,.2f}")
        print(f"  Cross-validation R²: {result['cv_mean']:.4f} (±{result['cv_std']*2:.4f})")
    
    # Select best model
    best_model_name = predictor.select_best_model()
    best_result = results[best_model_name]
    
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   Test R²: {best_result['test_r2']:.4f}")
    print(f"   Test RMSE: ${best_result['test_rmse']:,.2f}")
    
    # Feature importance
    if feature_importance is not None:
        print(f"\nTop 5 Most Important Features:")
        for i, (_, row) in enumerate(feature_importance.head(5).iterrows()):
            print(f"  {i+1}. {row['feature']}: {row['importance']:.4f}")
    
    return predictor, results, feature_importance

def demo_predictions(predictor):
    """Demonstrate making predictions"""
    print_section("5. MAKING PREDICTIONS")
    
    # Create sample houses
    sample_houses = pd.DataFrame({
        'square_feet': [1200, 1800, 2500, 3500, 5000],
        'bedrooms': [2, 3, 4, 5, 6],
        'bathrooms': [1, 2, 3, 4, 5],
        'age': [5, 10, 15, 20, 25],
        'distance_to_city': [3, 8, 12, 18, 25]
    })
    
    print("Sample houses for prediction:")
    print(sample_houses)
    
    # Make predictions
    predictions = predictor.make_predictions(sample_houses)
    
    if predictions is not None:
        sample_houses['predicted_price'] = predictions
        
        print("\n🏠 House Price Predictions:")
        print("-" * 60)
        
        for i, (_, house) in enumerate(sample_houses.iterrows()):
            print(f"House {i+1}:")
            print(f"  {house['bedrooms']} bedrooms, {house['bathrooms']} bathrooms")
            print(f"  {house['square_feet']} sqft, {house['age']} years old")
            print(f"  {house['distance_to_city']} miles from city")
            print(f"  Predicted Price: ${house['predicted_price']:,.2f}")
            print()

def demo_model_performance_visualization(visualizer, results, best_model_name):
    """Demonstrate model performance visualization"""
    print_section("6. MODEL PERFORMANCE VISUALIZATION")
    
    print("Creating model performance plots...")
    
    # Get best model results
    best_result = results[best_model_name]
    
    # Plot model performance
    visualizer.plot_model_performance(
        best_result['y_test'],
        best_result['y_pred_test']
    )
    
    # Plot feature importance
    if hasattr(best_result['model'], 'coef_'):
        feature_importance = np.abs(best_result['model'].coef_)
        visualizer.plot_feature_importance(
            feature_importance,
            ['Feature ' + str(i) for i in range(len(feature_importance))]
        )
    
    print("Model performance visualizations completed!")

def demo_interactive_dashboard(visualizer, df):
    """Demonstrate interactive dashboard"""
    print_section("7. INTERACTIVE DASHBOARD")
    
    print("Creating comprehensive interactive dashboard...")
    visualizer.create_dashboard(df)
    
    print("Interactive dashboard created and saved to 'plots/dashboard.html'")
    print("Open this file in a web browser to explore the interactive visualizations!")

def generate_demo_report(df, results, feature_importance):
    """Generate a demo report"""
    print_section("8. GENERATING DEMO REPORT")
    
    report_content = []
    report_content.append("# House Price Prediction Demo Report")
    report_content.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_content.append("")
    
    # Dataset information
    report_content.append("## Dataset Information")
    report_content.append(f"- Total houses: {len(df)}")
    report_content.append(f"- Features: {len(df.columns) - 1}")
    report_content.append(f"- Price range: ${df['price'].min():,.0f} - ${df['price'].max():,.0f}")
    report_content.append("")
    
    # Model performance
    report_content.append("## Model Performance")
    for model_name, result in results.items():
        report_content.append(f"### {model_name}")
        report_content.append(f"- Test R²: {result['test_r2']:.4f}")
        report_content.append(f"- Test RMSE: ${result['test_rmse']:,.2f}")
        report_content.append("")
    
    # Feature importance
    if feature_importance is not None:
        report_content.append("## Feature Importance")
        report_content.append("Top 10 features:")
        for i, (_, row) in enumerate(feature_importance.head(10).iterrows()):
            report_content.append(f"{i+1}. {row['feature']}: {row['importance']:.4f}")
    
    # Save report
    report_path = 'reports/demo_report.md'
    with open(report_path, 'w') as f:
        f.write('\n'.join(report_content))
    
    print(f"Demo report generated: {report_path}")

def main():
    """Main demo function"""
    print_section("HOUSE PRICE PREDICTION DEMO")
    print("This demo will walk you through the complete house price prediction pipeline.")
    print("Each step will be explained and demonstrated with real examples.")
    
    try:
        # Step 1: Data acquisition
        df = demo_data_acquisition()
        
        # Step 2: Data cleaning
        df_cleaned = demo_data_cleaning(df)
        
        # Step 3: Visualization
        visualizer = demo_visualization(df_cleaned)
        
        # Step 4: Model training
        predictor, results, feature_importance = demo_model_training(df_cleaned)
        
        # Step 5: Predictions
        demo_predictions(predictor)
        
        # Step 6: Model performance visualization
        best_model_name = predictor.select_best_model()
        demo_model_performance_visualization(visualizer, results, best_model_name)
        
        # Step 7: Interactive dashboard
        demo_interactive_dashboard(visualizer, df_cleaned)
        
        # Step 8: Generate report
        generate_demo_report(df_cleaned, results, feature_importance)
        
        # Final summary
        print_section("DEMO COMPLETED SUCCESSFULLY")
        print("🎉 Congratulations! You've completed the house price prediction demo.")
        print("\nWhat was accomplished:")
        print("✅ Downloaded/created house price dataset")
        print("✅ Cleaned data and engineered features")
        print("✅ Created comprehensive visualizations")
        print("✅ Trained multiple Linear Regression models")
        print("✅ Evaluated model performance")
        print("✅ Made predictions on sample houses")
        print("✅ Generated interactive dashboard")
        print("✅ Created analysis report")
        
        print("\n📁 Output files created:")
        print("- data/house_prices_cleaned.csv (cleaned dataset)")
        print("- models/house_price_model.pkl (trained model)")
        print("- plots/ (all visualization files)")
        print("- reports/demo_report.md (demo report)")
        
        print("\n🚀 Next steps:")
        print("1. Explore the generated visualizations in the 'plots' directory")
        print("2. Open 'plots/dashboard.html' for interactive analysis")
        print("3. Use the trained model for your own predictions")
        print("4. Modify the code to experiment with different features")
        
    except Exception as e:
        print(f"\n❌ Error during demo: {e}")
        print("Please check the error and try again.")

if __name__ == "__main__":
    main()

