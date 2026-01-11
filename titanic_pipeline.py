import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score, train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

class TitanicMLPipeline:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.imputers = {}
        self.models = {}
        self.results = {}
        
    def load_data(self):
        """
        Load the Titanic dataset from seaborn
        """
        import seaborn as sns
        df = sns.load_dataset('titanic')
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        return df
    
    def explore_data(self, df):
        """
        Explore the dataset to understand missing values, outliers, and structure
        """
        print("=== Dataset Overview ===")
        print(df.info())
        print("\n=== Missing Values ===")
        missing_values = df.isnull().sum()
        print(missing_values[missing_values > 0])
        print("\n=== Statistical Summary ===")
        print(df.describe())
        print("\n=== Value Counts for Categorical Features ===")
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            print(f"\n{col}:")
            print(df[col].value_counts())
    
    def handle_missing_values(self, df):
        """
        Handle missing and noisy data through imputation and removal
        """
        df_processed = df.copy()
        
        # Handle missing values in numerical columns
        # Age: Impute with median (robust to outliers)
        age_imputer = SimpleImputer(strategy='median')
        df_processed['age'] = age_imputer.fit_transform(df_processed[['age']]).ravel()
        self.imputers['age'] = age_imputer
        
        # Embarked: Impute with mode (most frequent)
        embarked_imputer = SimpleImputer(strategy='most_frequent')
        df_processed['embarked'] = embarked_imputer.fit_transform(df_processed[['embarked']]).ravel()
        self.imputers['embarked'] = embarked_imputer
        
        # Cabin: Create a binary feature indicating if cabin info exists
        df_processed['has_cabin'] = df_processed['deck'].notna().astype(int)
        
        # Convert categorical columns to string to handle missing values properly
        df_processed['deck'] = df_processed['deck'].astype(str)
        df_processed['deck'] = df_processed['deck'].replace('nan', 'Unknown')
        
        print("Missing values after imputation:")
        print(df_processed.isnull().sum()[df_processed.isnull().sum() > 0])
        
        return df_processed
    
    def detect_outliers(self, df, column):
        """
        Detect outliers using IQR method
        """
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
        return outliers
    
    def handle_outliers(self, df):
        """
        Handle outliers using capping method (less aggressive than removal)
        """
        df_processed = df.copy()
        
        # Handle outliers in 'fare' column
        fare_outliers = self.detect_outliers(df_processed, 'fare')
        print(f"Number of fare outliers: {len(fare_outliers)}")
        
        # Cap outliers instead of removing (to preserve data)
        Q1 = df_processed['fare'].quantile(0.25)
        Q3 = df_processed['fare'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        df_processed['fare'] = np.clip(df_processed['fare'], lower_bound, upper_bound)
        
        # Handle outliers in 'age' column
        age_outliers = self.detect_outliers(df_processed, 'age')
        print(f"Number of age outliers: {len(age_outliers)}")
        
        Q1 = df_processed['age'].quantile(0.25)
        Q3 = df_processed['age'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        df_processed['age'] = np.clip(df_processed['age'], lower_bound, upper_bound)
        
        return df_processed
    
    def feature_engineering(self, df):
        """
        Create new features and encode categorical variables
        """
        df_processed = df.copy()
        
        # Create family size feature
        df_processed['family_size'] = df_processed['sibsp'] + df_processed['parch'] + 1
        
        # Create title feature from name (using 'who' column as proxy)
        df_processed['title'] = df_processed['who'].map({'man': 'Mr', 'woman': 'Mrs', 'child': 'Child'})
        
        # Encode categorical variables
        categorical_cols = ['sex', 'embarked', 'class', 'who', 'adult_male', 'deck', 'embark_town', 'alive', 'title']
        
        for col in categorical_cols:
            if col in df_processed.columns:
                le = LabelEncoder()
                # Fill NaN values before encoding
                df_processed[col] = df_processed[col].astype(str)
                df_processed[col] = le.fit_transform(df_processed[col])
                self.label_encoders[col] = le
        
        return df_processed
    
    def feature_selection(self, df):
        """
        Select relevant features for the model
        """
        # Select important features for survival prediction
        features = [
            'pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 
            'embarked', 'family_size', 'has_cabin', 'title'
        ]
        
        # Ensure all selected features exist in the dataframe
        available_features = [f for f in features if f in df.columns]
        X = df[available_features]
        y = df['survived']
        
        print(f"Selected features: {available_features}")
        print(f"Feature shape: {X.shape}")
        
        return X, y
    
    def normalize_features(self, X_train, X_test):
        """
        Normalize or standardize features
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled
    
    def train_models(self, X_train, y_train):
        """
        Train three supervised learning models
        """
        # Decision Tree
        dt_model = DecisionTreeClassifier(random_state=42, max_depth=10)
        dt_model.fit(X_train, y_train)
        self.models['Decision Tree'] = dt_model
        
        # Naive Bayes
        nb_model = GaussianNB()
        nb_model.fit(X_train, y_train)
        self.models['Naive Bayes'] = nb_model
        
        # Support Vector Machine
        svm_model = SVC(random_state=42, probability=True)
        svm_model.fit(X_train, y_train)
        self.models['SVM'] = svm_model
        
        print("All models trained successfully!")
    
    def evaluate_models(self, X_test, y_test):
        """
        Evaluate models using cross-validation and test metrics
        """
        results = {}
        
        for name, model in self.models.items():
            # Cross-validation
            cv_scores = cross_val_score(model, X_test, y_test, cv=5, scoring='accuracy')
            
            # Predictions
            y_pred = model.predict(X_test)
            
            # Metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            results[name] = {
                'cv_scores': cv_scores,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'predictions': y_pred
            }
            
            print(f"\n=== {name} Results ===")
            print(f"Cross-validation scores: {cv_scores}")
            print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            print(f"Test Accuracy: {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1-score: {f1:.4f}")
        
        self.results = results
        return results
    
    def create_ensemble(self, X_train, y_train):
        """
        Apply Bagging to improve classification performance
        """
        # Bagging with Decision Tree as base estimator
        bagging_model = BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=42),
            n_estimators=10,
            random_state=42
        )
        bagging_model.fit(X_train, y_train)
        self.models['Bagging Ensemble'] = bagging_model
        
        # Boosting with AdaBoost
        boosting_model = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1),
            n_estimators=10,
            random_state=42
        )
        boosting_model.fit(X_train, y_train)
        self.models['Boosting Ensemble'] = boosting_model
        
        print("Ensemble models created successfully!")
    
    def evaluate_ensemble(self, X_test, y_test):
        """
        Evaluate ensemble models
        """
        ensemble_results = {}
        
        for name in ['Bagging Ensemble', 'Boosting Ensemble']:
            if name in self.models:
                model = self.models[name]
                
                # Cross-validation
                cv_scores = cross_val_score(model, X_test, y_test, cv=5, scoring='accuracy')
                
                # Predictions
                y_pred = model.predict(X_test)
                
                # Metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average='weighted')
                recall = recall_score(y_test, y_pred, average='weighted')
                f1 = f1_score(y_test, y_pred, average='weighted')
                
                ensemble_results[name] = {
                    'cv_scores': cv_scores,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'predictions': y_pred
                }
                
                print(f"\n=== {name} Results ===")
                print(f"Cross-validation scores: {cv_scores}")
                print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
                print(f"Test Accuracy: {accuracy:.4f}")
                print(f"Precision: {precision:.4f}")
                print(f"Recall: {recall:.4f}")
                print(f"F1-score: {f1:.4f}")
        
        # Add ensemble results to main results
        self.results.update(ensemble_results)
        return ensemble_results
    
    def plot_confusion_matrices(self, X_test, y_test):
        """
        Plot confusion matrices for all models
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        for idx, (name, result) in enumerate(self.results.items()):
            if idx >= 6:  # Limit to 6 subplots
                break
                
            cm = confusion_matrix(y_test, result['predictions'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx])
            axes[idx].set_title(f'{name}\nAccuracy: {result["accuracy"]:.4f}')
            axes[idx].set_xlabel('Predicted')
            axes[idx].set_ylabel('Actual')
        
        # Hide unused subplots
        for idx in range(len(self.results), 6):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_overfitting(self, X_train, X_test, y_train, y_test):
        """
        Analyze overfitting and explain mitigation techniques
        """
        print("\n=== Overfitting Analysis ===")
        
        # Compare training and test performance for Decision Tree
        dt_model = self.models['Decision Tree']
        train_score = dt_model.score(X_train, y_train)
        test_score = dt_model.score(X_test, y_test)
        
        print(f"Decision Tree - Training Accuracy: {train_score:.4f}")
        print(f"Decision Tree - Test Accuracy: {test_score:.4f}")
        print(f"Gap (Overfitting Indicator): {train_score - test_score:.4f}")
        
        if train_score - test_score > 0.1:
            print("Significant overfitting detected!")
            print("Mitigation strategies applied:")
            print("- Limited max_depth to 10 to prevent deep trees")
            print("- Ensemble methods (Bagging/Boosting) help reduce overfitting")
            print("- Cross-validation provides robust performance estimates")
        else:
            print("Model shows good generalization with minimal overfitting.")
    
    def run_pipeline(self):
        """
        Execute the complete machine learning pipeline
        """
        print("=== Loading Data ===")
        df = self.load_data()
        
        print("\n=== Data Exploration ===")
        self.explore_data(df)
        
        print("\n=== Handling Missing Values ===")
        df = self.handle_missing_values(df)
        
        print("\n=== Handling Outliers ===")
        df = self.handle_outliers(df)
        
        print("\n=== Feature Engineering ===")
        df = self.feature_engineering(df)
        
        print("\n=== Feature Selection ===")
        X, y = self.feature_selection(df)
        
        print("\n=== Splitting Data ===")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print("\n=== Normalizing Features ===")
        X_train_scaled, X_test_scaled = self.normalize_features(X_train, X_test)
        
        print("\n=== Training Models ===")
        self.train_models(X_train_scaled, y_train)
        
        print("\n=== Evaluating Models ===")
        self.evaluate_models(X_test_scaled, y_test)
        
        print("\n=== Creating Ensemble Models ===")
        self.create_ensemble(X_train_scaled, y_train)
        
        print("\n=== Evaluating Ensemble Models ===")
        self.evaluate_ensemble(X_test_scaled, y_test)
        
        print("\n=== Plotting Confusion Matrices ===")
        self.plot_confusion_matrices(X_test_scaled, y_test)
        
        print("\n=== Overfitting Analysis ===")
        self.analyze_overfitting(X_train_scaled, X_test_scaled, y_train, y_test)
        
        print("\n=== Ensemble Learning Justification ===")
        self.explain_ensemble_performance()
        
        return self.results
    
    def explain_ensemble_performance(self):
        """
        Justify why ensemble learning performs better on noisy data
        """
        print("\n=== Why Ensemble Learning Works Better on Noisy Data ===")
        print("1. Reduced Variance: Ensembles average out individual model errors,")
        print("   making them more robust to noise in the training data.")
        print("2. Better Generalization: Multiple models capture different patterns,")
        print("   reducing overfitting to noise-specific patterns.")
        print("3. Bagging reduces overfitting by training on different subsets.")
        print("4. Boosting focuses on difficult examples, improving performance on edge cases.")
        print("5. Ensemble methods provide more stable predictions than single models.")

# Main execution
if __name__ == "__main__":
    pipeline = TitanicMLPipeline()
    results = pipeline.run_pipeline()
    
    print("\n=== Final Results Summary ===")
    for model_name, metrics in results.items():
        print(f"{model_name}: Accuracy = {metrics['accuracy']:.4f}, "
              f"F1-score = {metrics['f1_score']:.4f}")