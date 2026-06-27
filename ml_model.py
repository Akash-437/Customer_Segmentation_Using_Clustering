import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

class MLModel:
    def __init__(self):
        self.kmeans = None
        self.scaler = StandardScaler()
        self.scaled_data = None
        self.n_clusters = 0
        self.wcss = []
        
    def calculate_elbow(self, data, max_clusters=10):
        try:
            self.scaled_data = self.scaler.fit_transform(data)
            self.wcss = []
            max_k = min(max_clusters, len(data) - 1)
            if max_k < 1:
                return False, "Not enough data points for clustering."
                
            for i in range(1, max_k + 1):
                kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
                kmeans.fit(self.scaled_data)
                self.wcss.append(kmeans.inertia_)
            return True, self.wcss
        except Exception as e:
            return False, str(e)
            
    def train_kmeans(self, data, n_clusters):
        try:
            self.n_clusters = n_clusters
            self.scaled_data = self.scaler.fit_transform(data)
            self.kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42, n_init=10)
            labels = self.kmeans.fit_predict(self.scaled_data)
            return True, labels
        except Exception as e:
            return False, str(e)
            
    def get_centroids(self):
        if self.kmeans is not None:
            # We want centroids in original scale, not scaled
            original_centroids = self.scaler.inverse_transform(self.kmeans.cluster_centers_)
            return original_centroids
        return None
        
    def predict(self, new_data):
        if self.kmeans is not None:
            try:
                scaled_new = self.scaler.transform([new_data])
                cluster = self.kmeans.predict(scaled_new)
                return True, cluster[0]
            except Exception as e:
                return False, str(e)
        return False, "Model not trained yet."
