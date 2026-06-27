import pandas as pd
import numpy as np

class DataProcessor:
    def __init__(self):
        self.df = None
        self.features = []
        
    def load_data(self, filepath):
        try:
            self.df = pd.read_csv(filepath)
            # Basic validation
            if self.df.empty:
                return False, "The dataset is empty."
            return True, "Dataset loaded successfully."
        except Exception as e:
            return False, f"Error loading dataset: {str(e)}"
            
    def get_data(self):
        return self.df
        
    def get_columns(self):
        if self.df is not None:
            return list(self.df.columns)
        return []
        
    def get_descriptive_stats(self):
        if self.df is not None:
            # Get statistics for numeric columns
            desc = self.df.describe().round(2)
            # Include categorical summary if needed
            return desc
        return None
        
    def get_correlation_matrix(self):
        if self.df is not None:
            # Only correlate numeric columns
            numeric_df = self.df.select_dtypes(include=[np.number])
            return numeric_df.corr()
        return None
        
    def set_features(self, columns):
        self.features = columns
        
    def get_feature_data(self):
        if self.df is not None and len(self.features) > 0:
            return self.df[self.features].values
        return None
        
    def append_clusters(self, labels):
        if self.df is not None:
            self.df['Cluster'] = labels
            
    def export_data(self, filepath):
        if self.df is not None:
            try:
                self.df.to_csv(filepath, index=False)
                return True, "Data exported successfully."
            except Exception as e:
                return False, f"Error exporting data: {str(e)}"
        return False, "No data to export."
