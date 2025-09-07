"""
Machine Learning Text Processor
Handles text vectorization, feature extraction, and ML-based classification.
"""

import re
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

class MLTextProcessor:
    """Handles machine learning-based text processing and classification."""
    
    def __init__(self, model_dir: str = "ml_models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        self.vectorizer = None
        self.models = {}
        self.label_encoders = {}
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        self.logger = logging.getLogger(__name__)
        
        # ML Model configurations
        self.ml_models_config = {
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
            'naive_bayes': MultinomialNB(alpha=0.1),
            'svm': SVC(kernel='linear', probability=True, random_state=42)
        }
    
    def preprocess_text(self, text: str) -> str:
        """Preprocess text for ML classification."""
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits, keep only letters and spaces
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and stem
        processed_tokens = [
            self.stemmer.stem(token) 
            for token in tokens 
            if token not in self.stop_words and len(token) > 2
        ]
        
        return ' '.join(processed_tokens)
    
    def extract_features(self, documents: List[str]) -> np.ndarray:
        """Extract TF-IDF features from documents."""
        if self.vectorizer is None:
            # Initialize vectorizer with optimized parameters
            self.vectorizer = TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 3),  # Use unigrams, bigrams, and trigrams
                min_df=2,  # Ignore terms that appear in less than 2 documents
                max_df=0.8,  # Ignore terms that appear in more than 80% of documents
                sublinear_tf=True,  # Use sublinear TF scaling
                stop_words='english'
            )
            
            # Preprocess documents
            processed_docs = [self.preprocess_text(doc) for doc in documents]
            features = self.vectorizer.fit_transform(processed_docs)
        else:
            processed_docs = [self.preprocess_text(doc) for doc in documents]
            features = self.vectorizer.transform(processed_docs)
        
        return features
    
    def train_facet_models(self, documents: List[str], labels_dict: Dict[str, List[str]], 
                          model_type: str = 'random_forest') -> Dict[str, Any]:
        """
        Train ML models for each classification facet.
        
        Args:
            documents: List of document texts
            labels_dict: Dictionary with facet names as keys and label lists as values
            model_type: Type of ML model to use
            
        Returns:
            Dictionary with training results and metrics
        """
        if model_type not in self.ml_models_config:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        # Extract features
        features = self.extract_features(documents)
        training_results = {}
        
        for facet_name, labels in labels_dict.items():
            self.logger.info(f"Training {model_type} model for facet: {facet_name}")
            
            # Skip facets with insufficient data
            unique_labels = list(set(labels))
            if len(unique_labels) < 2:
                self.logger.warning(f"Skipping {facet_name}: insufficient label variety")
                continue
            
            # Encode labels
            label_encoder = LabelEncoder()
            encoded_labels = label_encoder.fit_transform(labels)
            self.label_encoders[facet_name] = label_encoder
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                features, encoded_labels, test_size=0.2, random_state=42, stratify=encoded_labels
            )
            
            # Train model
            model = self.ml_models_config[model_type]
            model.fit(X_train, y_train)
            
            # Evaluate model
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, features, encoded_labels, cv=3)
            
            # Store model and results
            self.models[facet_name] = model
            training_results[facet_name] = {
                'accuracy': accuracy,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'unique_labels': unique_labels,
                'n_samples': len(labels)
            }
            
            self.logger.info(f"{facet_name} - Accuracy: {accuracy:.3f}, CV: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
        
        return training_results
    
    def predict_document(self, text: str) -> Dict[str, Any]:
        """
        Predict classification for a single document using trained ML models.
        
        Args:
            text: Document text to classify
            
        Returns:
            Dictionary with predictions for each facet
        """
        if not self.models or self.vectorizer is None:
            return {'error': 'Models not trained. Please train models first.'}
        
        # Extract features for the document
        features = self.extract_features([text])
        predictions = {}
        
        for facet_name, model in self.models.items():
            if facet_name in self.label_encoders:
                # Get prediction probabilities
                pred_proba = model.predict_proba(features)[0]
                predicted_class_idx = np.argmax(pred_proba)
                confidence = pred_proba[predicted_class_idx]
                
                # Decode label
                predicted_label = self.label_encoders[facet_name].inverse_transform([predicted_class_idx])[0]
                
                predictions[facet_name] = {
                    'predicted_class': predicted_label,
                    'confidence': float(confidence),
                    'all_probabilities': {
                        self.label_encoders[facet_name].inverse_transform([i])[0]: float(prob)
                        for i, prob in enumerate(pred_proba)
                    }
                }
        
        return predictions
    
    def save_models(self) -> bool:
        """Save trained models and vectorizer to disk."""
        try:
            # Save vectorizer
            if self.vectorizer is not None:
                with open(self.model_dir / 'vectorizer.pkl', 'wb') as f:
                    pickle.dump(self.vectorizer, f)
            
            # Save models
            for facet_name, model in self.models.items():
                with open(self.model_dir / f'model_{facet_name}.pkl', 'wb') as f:
                    pickle.dump(model, f)
            
            # Save label encoders
            for facet_name, encoder in self.label_encoders.items():
                with open(self.model_dir / f'encoder_{facet_name}.pkl', 'wb') as f:
                    pickle.dump(encoder, f)
            
            self.logger.info(f"Models saved to {self.model_dir}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error saving models: {str(e)}")
            return False
    
    def load_models(self) -> bool:
        """Load trained models from disk."""
        try:
            # Load vectorizer
            vectorizer_path = self.model_dir / 'vectorizer.pkl'
            if vectorizer_path.exists():
                with open(vectorizer_path, 'rb') as f:
                    self.vectorizer = pickle.load(f)
            
            # Load models and encoders
            self.models = {}
            self.label_encoders = {}
            
            for model_file in self.model_dir.glob('model_*.pkl'):
                facet_name = model_file.stem.replace('model_', '')
                with open(model_file, 'rb') as f:
                    self.models[facet_name] = pickle.load(f)
            
            for encoder_file in self.model_dir.glob('encoder_*.pkl'):
                facet_name = encoder_file.stem.replace('encoder_', '')
                with open(encoder_file, 'rb') as f:
                    self.label_encoders[facet_name] = pickle.load(f)
            
            self.logger.info(f"Loaded {len(self.models)} models from {self.model_dir}")
            return len(self.models) > 0
            
        except Exception as e:
            self.logger.error(f"Error loading models: {str(e)}")
            return False
    
    def get_feature_importance(self, facet_name: str, top_n: int = 20) -> List[Tuple[str, float]]:
        """Get feature importance for a specific facet (if using tree-based model)."""
        if facet_name not in self.models or self.vectorizer is None:
            return []
        
        model = self.models[facet_name]
        
        # Only works for tree-based models
        if hasattr(model, 'feature_importances_'):
            feature_names = self.vectorizer.get_feature_names_out()
            importance_scores = model.feature_importances_
            
            # Sort features by importance
            feature_importance = list(zip(feature_names, importance_scores))
            feature_importance.sort(key=lambda x: x[1], reverse=True)
            
            return feature_importance[:top_n]
        
        return []