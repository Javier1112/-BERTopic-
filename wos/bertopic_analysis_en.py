#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Metaverse Library Literature Topic Analysis
Using BERTopic model for English text topic modeling
"""

import pandas as pd
from collections import Counter
from pathlib import Path
import re
from sklearn.feature_extraction.text import CountVectorizer
from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import warnings
# New imports for English NLP
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
warnings.filterwarnings('ignore')

# English version, no special font settings needed for matplotlib
# plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
# plt.rcParams['axes.unicode_minus'] = False

class EnglishBERTopicAnalyzer:
    """English BERTopic Topic Analyzer"""
    
    def __init__(self):
        """Initialize the analyzer"""
        # Download NLTK data if not available
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            print("Downloading NLTK stopwords...")
            nltk.download('stopwords')
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            print("Downloading NLTK punkt tokenizer...")
            nltk.download('punkt')
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            print("Downloading NLTK WordNet...")
            nltk.download('wordnet')
        try:
            nltk.data.find('tokenizers/punkt_tab') # Add check for punkt_tab
        except LookupError:
            print("Downloading NLTK punkt_tab...")
            nltk.download('punkt_tab') # Download punkt_tab

        # Define stop words for English academic text
        stop_words_english = set(stopwords.words('english'))
        domain_stop_words = [
            # Retrieval terms: Library & Metaverse
            'library', 'libraries', 'librarian', 'librarianship',
            'metaverse', 'metaverses', 'virtual', 'reality',
            'augmented', 'mixed', 'extended', 'immersive',
            'world', 'worlds', 'environment', 'environments',
            # Academic jargon
            'study', 'paper', 'research', 'article', 'articles',
            'purpose', 'method', 'methods', 'methodology',
            'results', 'result', 'conclusion', 'conclusions',
            'findings', 'finding', 'analysis', 'approach',
            'based', 'data', 'introduction', 'discussion',
            'literature', 'review', 'abstract'
        ]
        custom_stop_words = {
            'study', 'research', 'paper', 'article', 'journal', 'analysis', 'results', 
            'conclusion', 'introduction', 'discussion', 'abstract', 'figure', 'table',
            'method', 'approach', 'system', 'model', 'data', 'based', 'propose', 'et', 'al',
            'use', 'provide', 'develop', 'show', 'present', 'describe', 'explore', 'examine',
            'also', 'however', 'therefore', 'within', 'among', 'without', 'fig', 'ie', 'would', 'could', 'should', 'indonesia', 'nigeria', 
        }
        self.stop_words = stop_words_english.union(custom_stop_words).union(domain_stop_words)
        
        # Create a vectorizer for English words
        self.vectorizer = CountVectorizer(
            max_features=5000,
            min_df=3,  
            max_df=0.95,  
            ngram_range=(1, 2)
        )
        
        # Set diversity parameter (diversity=0.6)
        self.diversity = 0.6
        
        # Create BERTopic model (configured for English semantic understanding)
        # Import MMR for diversity control
        from bertopic.representation import MaximalMarginalRelevance
        
        # Create MMR representation model, diversity=0.6
        mmr_model = MaximalMarginalRelevance(diversity=0.6)
        
        self.model = BERTopic(
            language="english",
            # Use a dedicated English embedding model
            embedding_model="all-MiniLM-L6-v2",
            umap_model=UMAP(
                n_components=10, # Increased to 10 for better separation
                n_neighbors=15,  
                min_dist=0.1,   
                metric='cosine',
                random_state=42
            ),
            hdbscan_model=HDBSCAN(
                min_cluster_size=5, 
                min_samples=5,       
                metric='euclidean',
                cluster_selection_method='eom',
                prediction_data=True  # Ensure prediction data is generated
            ),
            calculate_probabilities=False,  # Temporarily disable probability calculation to avoid errors
            nr_topics=10,  # Set to 10 topics as requested (topics=10)
            vectorizer_model=self.vectorizer,
            representation_model=mmr_model,  # Add MMR diversity control (diversity=0.6)
            verbose=True
        )
        
    def load_data(self, file_path):
        """Load CSV or Excel data"""
        print("Loading data...")
        try:
            data_path = Path(file_path)
            if not data_path.exists():
                raise FileNotFoundError(f"{file_path} does not exist.")
            
            if data_path.suffix.lower() in {'.xls', '.xlsx'}:
                df = pd.read_excel(data_path)
            else:
                df = pd.read_csv(data_path, encoding='utf-8')
            
            print(f"Successfully loaded {len(df)} records from {data_path.name}.")
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return None

    def clean_data(self, df):
        """Handle missing values and prepare combined keyword field."""
        if df is None or df.empty:
            return pd.DataFrame()
        
        print("Cleaning data and preparing corpus fields...")
        cleaned_df = df.copy()
        
        text_columns = [
            'Article Title',
            'Abstract',
            'Author Keywords',
            'Keywords Plus'
        ]
        
        # Ensure expected columns exist
        for column in text_columns:
            if column not in cleaned_df.columns:
                cleaned_df[column] = ""
        
        # Fill missing values and strip whitespace
        for column in text_columns:
            cleaned_df[column] = (
                cleaned_df[column]
                .fillna('')
                .astype(str)
                .str.strip()
            )
        
        def merge_keywords(row):
            keywords = []
            seen = set()
            for column in ['Author Keywords', 'Keywords Plus']:
                raw_value = row.get(column, '')
                if not raw_value:
                    continue
                parts = re.split(r';|,', raw_value)
                for part in parts:
                    token = part.strip()
                    if not token:
                        continue
                    normalized = token.lower()
                    if normalized not in seen:
                        seen.add(normalized)
                        keywords.append(normalized)
            return ' '.join(keywords)
        
        cleaned_df['combined_keywords'] = cleaned_df.apply(merge_keywords, axis=1)
        
        # Keep only rows with at least one text-bearing field
        before_count = len(cleaned_df)
        mask = (
            cleaned_df['Article Title'].str.len() > 0
        ) | (
            cleaned_df['Abstract'].str.len() > 0
        ) | (
            cleaned_df['combined_keywords'].str.len() > 0
        )
        cleaned_df = cleaned_df[mask].copy()
        removed = before_count - len(cleaned_df)
        if removed > 0:
            print(f"Removed {removed} records with no title, abstract, or keywords.")
        print(f"Records remaining after cleaning: {len(cleaned_df)}")
        return cleaned_df
    
    def preprocess_text(self, text):
        """Text preprocessing for English"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation and numbers, keeping only letters and spaces
        text = re.sub(r'[^a-z\s]', '', str(text))
        
        # Tokenize
        words = nltk.word_tokenize(text)
        
        # Lemmatize and filter stop words
        lemmatizer = WordNetLemmatizer()
        filtered_words = []
        for word in words:
            # Check if the word consists of alphabetic characters and has length >= 2
            if word.isalpha() and len(word) >= 2 and word not in self.stop_words:
                lemmatized_word = lemmatizer.lemmatize(word)
                filtered_words.append(lemmatized_word)
                
        return ' '.join(filtered_words)
    
    def prepare_documents(self, df):
        """Prepare document data"""
        print("Preprocessing text data...")
        
        documents = []
        for _, row in df.iterrows():
            title = str(row.get('Article Title', '') or '').strip()
            abstract = str(row.get('Abstract', '') or '').strip()
            keywords = str(row.get('combined_keywords', '') or '').strip()
            
            combined_parts = [part for part in [title, abstract, keywords] if part]
            combined_text = ' '.join(combined_parts)
            
            processed_text = self.preprocess_text(combined_text)
            
            if len(processed_text.strip()) > 10:  # Ensure text has enough content
                documents.append(processed_text)
        
        print(f"Preprocessing complete. Number of valid documents: {len(documents)}")
        
        # Print some sample documents
        print("\nSample processed documents:")
        print("-" * 50)
        for i, doc in enumerate(documents[:3]):
            print(f"Document {i+1}: {doc[:100]}...")
        
        return documents
    
    def fit_model(self, documents):
        """Train the BERTopic model"""
        print("\nTraining BERTopic model...")
        print("Model configuration:")
        print(f"  - Language: English")
        print(f"  - Embedding model: all-MiniLM-L6-v2")
        print(f"  - UMAP params: n_components=10, n_neighbors=25, min_dist=0.1, metric='cosine'")
        print(f"  - HDBSCAN params: min_cluster_size=3, min_samples=1 (optimized for small datasets)")
        print(f"  - Diversity param: diversity=0.6 (MMR)")
        print(f"  - Calculate probabilities: False")
        print(f"  - Number of topics: 10")
        print(f"  - Number of documents: {len(documents)}")
        
        try:
            # Attempt to train the model
            topics, probabilities = self.model.fit_transform(documents)
            print(f"\nModel training complete! Identified {len(set(topics))} topics.")
            
            # Display topic distribution
            topic_counts = Counter(topics)
            print(f"Topic distribution:")
            for topic_id, count in sorted(topic_counts.items()):
                if topic_id == -1:
                    print(f"  Outlier Topic: {count} documents")
                else:
                    print(f"  Topic {topic_id}: {count} documents")
            
            return topics, probabilities
        
        except Exception as e:
            print(f"Training failed with original config: {e}")
            print("Attempting with a simplified configuration...")
            
            # Try a simpler configuration
            try:
                simple_model = BERTopic(
                    language="english",
                    embedding_model="all-MiniLM-L6-v2",
                    umap_model=UMAP(
                        n_components=5,
                        n_neighbors=20,
                        min_dist=0.0,
                        metric='cosine',
                        random_state=42
                    ),
                    hdbscan_model=HDBSCAN(
                        min_cluster_size=3,  # Adjusted for small datasets
                        min_samples=1,
                        metric='euclidean'
                    ),
                    nr_topics=10,
                    vectorizer_model=self.vectorizer,
                    verbose=True
                )
                
                topics, probabilities = simple_model.fit_transform(documents)
                self.model = simple_model  # Update the model reference
                
                print(f"\nSuccessfully trained with simplified config! Identified {len(set(topics))} topics.")
                
                # Display topic distribution
                topic_counts = Counter(topics)
                print(f"Topic distribution:")
                for topic_id, count in sorted(topic_counts.items()):
                    if topic_id == -1:
                        print(f"  Outlier Topic: {count} documents")
                    else:
                        print(f"  Topic {topic_id}: {count} documents")
                
                return topics, probabilities
                
            except Exception as e2:
                print(f"Simplified config also failed: {e2}")
                import traceback
                traceback.print_exc()
                return None, None
    
    def get_topic_info(self):
        """Get topic information"""
        topic_info = self.model.get_topic_info()
        print("\nTopic Overview:")
        print("=" * 60)
        for idx, row in topic_info.iterrows():
            if row['Topic'] != -1:  # Skip outlier topic
                print(f"Topic {row['Topic']}: {row['Count']} documents")
                # Get topic keywords
                topic_words = self.model.get_topic(row['Topic'])
                keywords = [word for word, score in topic_words[:5]]
                print(f"  Keywords: {', '.join(keywords)}")
                print()
        return topic_info
    
    def visualize_topics(self):
        """Visualize topics"""
        print("Generating topic visualization charts...")
        
        try:
            # 1. Intertopic Distance Map
            fig1 = self.model.visualize_topics()
            fig1.write_html("topic_intertopic_distance.html")
            print("Intertopic distance map saved as topic_intertopic_distance.html")
            
        except Exception as e:
            print(f"Error generating intertopic distance map: {e}")
        
        try:
            # 2. Topic Hierarchy
            fig2 = self.model.visualize_hierarchy()
            fig2.write_html("topic_hierarchy.html")
            print("Topic hierarchy chart saved as topic_hierarchy.html")
            
        except Exception as e:
            print(f"Error generating topic hierarchy chart: {e}")
        
        try:
            # 3. Topic Barchart
            fig3 = self.model.visualize_barchart()
            fig3.write_html("topic_barchart.html")
            print("Topic barchart saved as topic_barchart.html")
            
        except Exception as e:
            print(f"Error generating topic barchart: {e}")
        
        try:
            # 4. Topic Heatmap
            fig4 = self.model.visualize_heatmap()
            fig4.write_html("topic_heatmap.html")
            print("Topic similarity heatmap saved as topic_heatmap.html")
            
        except Exception as e:
            print(f"Error generating topic heatmap: {e}")
    
    def save_results(self, documents, topics):
        """Save analysis results"""
        print("Saving analysis results...")
        
        # Create results DataFrame
        results_df = pd.DataFrame({
            'document': documents,
            'topic': topics
        })
        
        # Add topic information
        topic_info = self.model.get_topic_info()
        topic_names = {}
        for idx, row in topic_info.iterrows():
            if row['Topic'] != -1:
                topic_words = self.model.get_topic(row['Topic'])
                keywords = [word for word, score in topic_words[:3]]
                topic_names[row['Topic']] = f"Topic {row['Topic']}: {'-'.join(keywords)}"
            else:
                topic_names[row['Topic']] = "Outlier Topic"
        
        results_df['topic_name'] = results_df['topic'].map(topic_names)
        
        # Save to CSV
        results_df.to_csv('bertopic_document_topics_en.csv', index=False, encoding='utf-8-sig')
        print("Document-topic assignments saved to bertopic_document_topics_en.csv")
        
        # Save detailed topic information
        detailed_topics = []
        for topic_id in set(topics):
            if topic_id != -1:
                topic_words = self.model.get_topic(topic_id)
                detailed_topics.append({
                    'topic_id': topic_id,
                    'document_count': sum(1 for t in topics if t == topic_id),
                    'top_words': ', '.join([f"{word}({score:.3f})" for word, score in topic_words[:10]])
                })
        
        topics_df = pd.DataFrame(detailed_topics)
        topics_df.to_csv('bertopic_topic_details_en.csv', index=False, encoding='utf-8-sig')
        print("Detailed topic information saved to bertopic_topic_details_en.csv")
    
    def analyze(self, file_path):
        """Execute the complete topic analysis workflow"""
        print("Starting English BERTopic Analysis for Metaverse Library Literature")
        print("=" * 60)
        
        # 1. Load data
        df = self.load_data(file_path)
        if df is None:
            return
        
        # 2. Clean and preprocess data
        cleaned_df = self.clean_data(df)
        if cleaned_df.empty:
            print("No valid records available after cleaning. Exiting.")
            return
        
        documents = self.prepare_documents(cleaned_df)
        if not documents:
            print("No valid documents found for analysis.")
            return
        
        # 3. Train model
        topics, probabilities = self.fit_model(documents)
        if topics is None: # Removed the unneeded if topics is None check that was redundant
            return
        
        # 4. Analyze results
        topic_info = self.get_topic_info()
        
        # 5. Visualize
        self.visualize_topics()
        
        # 6. Save results
        self.save_results(documents, topics)
        
        print("\nAnalysis complete!")
        print("=" * 60)
        print("Generated files:")
        print("- bertopic_document_topics_en.csv: Document-topic assignments")
        print("- bertopic_topic_details_en.csv: Detailed topic information")
        print("- topic_intertopic_distance.html: Intertopic distance map")
        print("- topic_hierarchy.html: Topic hierarchy")
        print("- topic_barchart.html: Topic barchart")
        print("- topic_heatmap.html: Topic similarity heatmap")

def main():
    """Main function"""
    # Create an analyzer instance
    analyzer = EnglishBERTopicAnalyzer()
    
    # Execute analysis (defaulting to the user's WoS export)
    csv_file = "170.xls"
    analyzer.analyze(csv_file)

if __name__ == "__main__":
    main()
