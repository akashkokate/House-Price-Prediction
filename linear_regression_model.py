import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression
import joblib
import os

class HousePricePredictor:
    """
    Comprehensive Linear Regression model for house price prediction
    """
    
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_selector = None
        self.poly_features = None
        self.best_model = None
        self.feature_names = None
        
        # Create models directory
        if not os.path.exists('models'):
            os.makedirs('models')
    
    def load_data(self, file_path):
        """Load the cleaned dataset"""
        try:
            df = pd.read_csv(file_path)
            print(f"Data loaded successfully: {df.shape}")
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def prepare_features(self, df, target_col='price', use_polynomial=False, degree=2):
        """Prepare features for modeling"""
        print("=" * 50)
        print("FEATURE PREPARATION")
        print("=" * 50)
        
        # Separate features and target
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        self.feature_names = X.columns.tolist()
        print(f"Original features: {len(self.feature_names)}")
        print(f"Features: {self.feature_names}")
        
        # Feature selection
        if len(self.feature_names) > 5:
            self.feature_selector = SelectKBest(score_func=f_regression, k=10)
            X_selected = self.feature_selector.fit_transform(X, y)
            selected_features = X.columns[self.feature_selector.get_support()].tolist()
            X = X[selected_features]
            self.feature_names = selected_features
            print(f"Selected features: {len(self.feature_names)}")
            print(f"Selected features: {self.feature_names}")
        
        # Polynomial features
        if use_polynomial:
            self.poly_features = PolynomialFeatures(degree=degree, include_bias=False)
            X_poly = self.poly_features.fit_transform(X)
            poly_feature_names = self.poly_features.get_feature_names_out(self.feature_names)
            X = pd.DataFrame(X_poly, columns=poly_feature_names)
            self.feature_names = poly_feature_names.tolist()
            print(f"Polynomial features created: {len(self.feature_names)}")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=self.feature_names)
        
        print(f"Final feature matrix shape: {X_scaled.shape}")
        return X_scaled, y
    
    def train_models(self, X, y, test_size=0.2, random_state=42):
        """Train multiple linear regression models"""
        print("\n" + "=" * 50)
        print("MODEL TRAINING")
        print("=" * 50)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        
        # Define models
        models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(),
            'Lasso Regression': Lasso(),
            'Elastic Net': ElasticNet()
        }
        
        # Train models
        results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            # Calculate metrics
            train_r2 = r2_score(y_train, y_pred_train)
            test_r2 = r2_score(y_test, y_pred_test)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            train_mae = mean_absolute_error(y_train, y_pred_train)
            test_mae = mean_absolute_error(y_test, y_pred_test)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
            
            results[name] = {
                'model': model,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'y_pred_test': y_pred_test,
                'y_test': y_test
            }
            
            print(f"  Train R²: {train_r2:.4f}")
            print(f"  Test R²: {test_r2:.4f}")
            print(f"  Train RMSE: {train_rmse:.2f}")
            print(f"  Test RMSE: {test_rmse:.2f}")
            print(f"  CV R²: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        self.models = results
        return X_train, X_test, y_train, y_test, results
    
    def hyperparameter_tuning(self, X, y, model_type='ridge'):
        """Perform hyperparameter tuning"""
        print("\n" + "=" * 50)
        print("HYPERPARAMETER TUNING")
        print("=" * 50)
        
        if model_type == 'ridge':
            model = Ridge()
            param_grid = {
                'alpha': [0.001, 0.01, 0.1, 1, 10, 100],
                'solver': ['auto', 'svd', 'cholesky', 'lsqr', 'sparse_cg']
            }
        elif model_type == 'lasso':
            model = Lasso()
            param_grid = {
                'alpha': [0.001, 0.01, 0.1, 1, 10, 100],
                'max_iter': [1000, 2000, 3000]
            }
        elif model_type == 'elasticnet':
            model = ElasticNet()
            param_grid = {
                'alpha': [0.001, 0.01, 0.1, 1, 10],
                'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
            }
        else:
            print("Invalid model type for hyperparameter tuning")
            return None
        
        # Grid search
        grid_search = GridSearchCV(
            model, param_grid, cv=5, scoring='r2', n_jobs=-1, verbose=1
        )
        grid_search.fit(X, y)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def select_best_model(self):
        """Select the best performing model"""
        print("\n" + "=" * 50)
        print("MODEL SELECTION")
        print("=" * 50)
        
        best_score = -np.inf
        best_model_name = None
        
        for name, result in self.models.items():
            # Use a combination of test R² and CV score
            combined_score = result['test_r2'] * 0.7 + result['cv_mean'] * 0.3
            
            print(f"{name}:")
            print(f"  Test R²: {result['test_r2']:.4f}")
            print(f"  CV R²: {result['cv_mean']:.4f}")
            print(f"  Combined Score: {combined_score:.4f}")
            
            if combined_score > best_score:
                best_score = combined_score
                best_model_name = name
        
        self.best_model = self.models[best_model_name]['model']
        print(f"\nBest model: {best_model_name}")
        print(f"Best combined score: {best_score:.4f}")
        
        return best_model_name
    
    def analyze_feature_importance(self):
        """Analyze feature importance for the best model"""
        print("\n" + "=" * 50)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("=" * 50)
        
        if self.best_model is None:
            print("No best model selected. Run select_best_model() first.")
            return None
        
        # Get feature importance
        if hasattr(self.best_model, 'coef_'):
            importance = np.abs(self.best_model.coef_)
        else:
            print("Model doesn't have feature importance attributes")
            return None
        
        # Create feature importance DataFrame
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        print("Top 10 most important features:")
        print(feature_importance.head(10))
        
        return feature_importance
    
    def make_predictions(self, X_new):
        """Make predictions on new data"""
        if self.best_model is None:
            print("No model trained. Run train_models() first.")
            return None
        
        # Apply feature selection if used
        if self.feature_selector is not None:
            X_new = self.feature_selector.transform(X_new)
        
        # Apply polynomial features if used
        if self.poly_features is not None:
            X_new = self.poly_features.transform(X_new)
        
        # Scale features
        X_new_scaled = self.scaler.transform(X_new)
        
        # Make predictions
        predictions = self.best_model.predict(X_new_scaled)
        
        return predictions
    
    def save_model(self, filename='house_price_model.pkl'):
        """Save the trained model"""
        if self.best_model is None:
            print("No model to save. Train a model first.")
            return
        
        model_data = {
            'model': self.best_model,
            'scaler': self.scaler,
            'feature_selector': self.feature_selector,
            'poly_features': self.poly_features,
            'feature_names': self.feature_names
        }
        
        joblib.dump(model_data, f'models/{filename}')
        print(f"Model saved to models/{filename}")
    
    def load_model(self, filename='house_price_model.pkl'):
        """Load a trained model"""
        try:
            model_data = joblib.load(f'models/{filename}')
            self.best_model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_selector = model_data['feature_selector']
            self.poly_features = model_data['poly_features']
            self.feature_names = model_data['feature_names']
            print(f"Model loaded from models/{filename}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def generate_sample_predictions(self):
        """Generate sample predictions for demonstration"""
        print("\n" + "=" * 50)
        print("SAMPLE PREDICTIONS")
        print("=" * 50)
        
        if self.best_model is None:
            print("No model available for predictions")
            return
        
        # Create sample data with all required features
        sample_data = pd.DataFrame({
            'square_feet': [1500, 2000, 3000, 4000],
            'bedrooms': [2, 3, 4, 5],
            'bathrooms': [2, 2, 3, 4],
            'age': [10, 5, 15, 20],
            'distance_to_city': [5, 10, 15, 20]
        })
        
        # Add all engineered features that the model expects
        sample_data['price_per_sqft'] = 150  # Placeholder value
        sample_data['bedroom_bathroom_ratio'] = sample_data['bedrooms'] / sample_data['bathrooms']
        sample_data['square_feet_squared'] = sample_data['square_feet'] ** 2
        sample_data['age_squared'] = sample_data['age'] ** 2
        
        # Add categorical features
        sample_data['size_category'] = pd.cut(sample_data['square_feet'], 
                                            bins=5, 
                                            labels=[0, 1, 2, 3, 4]).astype(int)
        sample_data['age_category'] = pd.cut(sample_data['age'], 
                                           bins=5, 
                                           labels=[0, 1, 2, 3, 4]).astype(int)
        
        # Make predictions
        predictions = self.make_predictions(sample_data)
        
        if predictions is not None:
            sample_data['predicted_price'] = predictions
            
            print("Sample predictions:")
            print(sample_data[['square_feet', 'bedrooms', 'bathrooms', 'age', 'predicted_price']])
    
    def comprehensive_analysis(self, df, target_col='price'):
        """Run comprehensive analysis pipeline"""
        print("Starting comprehensive house price prediction analysis...")
        
        # Prepare features
        X, y = self.prepare_features(df, target_col, use_polynomial=True)
        
        # Train models
        X_train, X_test, y_train, y_test, results = self.train_models(X, y)
        
        # Select best model
        best_model_name = self.select_best_model()
        
        # Analyze feature importance
        feature_importance = self.analyze_feature_importance()
        
        # Save model
        self.save_model()
        
        # Generate sample predictions
        self.generate_sample_predictions()
        
        return results, feature_importance

def main():
    """Main function to run the complete analysis"""
    predictor = HousePricePredictor()
    
    # Load data
    df = predictor.load_data('data/house_prices_cleaned.csv')
    
    if df is not None:
        # Run comprehensive analysis
        results, feature_importance = predictor.comprehensive_analysis(df)
        
        print("\n" + "=" * 50)
        print("ANALYSIS COMPLETED")
        print("=" * 50)
        print("Check the 'models' directory for saved models")
        print("Use the visualization module to create performance plots")

if __name__ == "__main__":
    main()
