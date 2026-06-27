import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import ttkbootstrap as tb
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import traceback

# ==========================================
# Data Processor Module
# ==========================================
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
            return self.df.describe().round(2)
        return None
        
    def get_correlation_matrix(self):
        if self.df is not None:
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


# ==========================================
# ML Model Module
# ==========================================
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


# ==========================================
# Visualization Module
# ==========================================
class Visualizer:
    def __init__(self):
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
        
        f1, f2 = features[0], features[1]
        
        scatter = ax.scatter(df[f1], df[f2], c=labels, cmap='viridis', alpha=0.7, edgecolors='w', s=50)
        
        if centroids is not None:
            ax.scatter(centroids[:, 0], centroids[:, 1], s=200, c='red', marker='X', label='Centroids', edgecolors='black')
            ax.legend()
            
        ax.set_title('Customer Segments', fontsize=14, pad=10)
        ax.set_xlabel(f1)
        ax.set_ylabel(f2)
        
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label('Cluster')
        
        fig.tight_layout()
        return fig


# ==========================================
# GUI Module
# ==========================================
class CustomerSegmentationApp(tb.Window):
    def __init__(self):
        super().__init__(themename="darkly")
        self.title("Customer Segmentation Dashboard")
        self.geometry("1024x768")
        
        self.data_processor = DataProcessor()
        self.ml_model = MLModel()
        self.visualizer = Visualizer()
        
        self.selected_features = []
        self._setup_ui()
        
    def _setup_ui(self):
        self.sidebar = tb.Frame(self, bootstyle="secondary", width=200)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y)
        
        self.main_container = tb.Frame(self)
        self.main_container.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        self.pages = {}
        
        nav_buttons = [
            ("Dashboard", self.show_dashboard),
            ("Upload Dataset", self.show_upload),
            ("Dataset Analysis", self.show_analysis),
            ("Visualizations", self.show_visualizations),
            ("K-Means Clustering", self.show_kmeans),
            ("Cluster Results", self.show_results),
            ("Customer Prediction", self.show_prediction),
            ("About", self.show_about)
        ]
        
        tb.Label(self.sidebar, text="Menu", font=("Helvetica", 16, "bold"), bootstyle="inverse-secondary").pack(pady=20)
        
        for text, command in nav_buttons:
            btn = tb.Button(self.sidebar, text=text, command=command, bootstyle="primary-outline", width=20)
            btn.pack(pady=5, padx=10)
            
        self._init_pages()
        self.show_dashboard()
        
    def _init_pages(self):
        for page_name in ["Dashboard", "Upload", "Analysis", "Visualizations", "KMeans", "Results", "Prediction", "About"]:
            frame = tb.Frame(self.main_container)
            self.pages[page_name] = frame
            
        self._build_dashboard()
        self._build_upload()
        self._build_analysis()
        self._build_visualizations()
        self._build_kmeans()
        self._build_results()
        self._build_prediction()
        self._build_about()
        
    def _hide_all_pages(self):
        for frame in self.pages.values():
            frame.pack_forget()
            
    def show_dashboard(self):
        self._hide_all_pages()
        self.pages["Dashboard"].pack(fill=tk.BOTH, expand=True)
        
    def show_upload(self):
        self._hide_all_pages()
        self.pages["Upload"].pack(fill=tk.BOTH, expand=True)
        
    def show_analysis(self):
        self._hide_all_pages()
        self._refresh_analysis()
        self.pages["Analysis"].pack(fill=tk.BOTH, expand=True)
        
    def show_visualizations(self):
        self._hide_all_pages()
        self._refresh_visualizations()
        self.pages["Visualizations"].pack(fill=tk.BOTH, expand=True)
        
    def show_kmeans(self):
        self._hide_all_pages()
        self._refresh_kmeans_page()
        self.pages["KMeans"].pack(fill=tk.BOTH, expand=True)
        
    def show_results(self):
        self._hide_all_pages()
        self._refresh_results()
        self.pages["Results"].pack(fill=tk.BOTH, expand=True)
        
    def show_prediction(self):
        self._hide_all_pages()
        self._refresh_prediction()
        self.pages["Prediction"].pack(fill=tk.BOTH, expand=True)
        
    def show_about(self):
        self._hide_all_pages()
        self.pages["About"].pack(fill=tk.BOTH, expand=True)

    def _build_dashboard(self):
        frame = self.pages["Dashboard"]
        tb.Label(frame, text="Customer Segmentation Dashboard", font=("Helvetica", 24, "bold")).pack(pady=20)
        tb.Label(frame, text="Welcome to the Machine Learning Customer Segmentation Tool.", font=("Helvetica", 12)).pack(pady=10)
        tb.Label(frame, text="Navigate using the sidebar to upload your dataset, analyze features,\nand perform K-Means Clustering.", justify=tk.CENTER).pack(pady=10)

    def _build_upload(self):
        frame = self.pages["Upload"]
        tb.Label(frame, text="Upload Dataset", font=("Helvetica", 20, "bold")).pack(pady=20)
        self.upload_label = tb.Label(frame, text="No file selected")
        self.upload_label.pack(pady=10)
        btn = tb.Button(frame, text="Browse CSV", bootstyle="success", command=self._handle_upload)
        btn.pack(pady=10)
        self.status_var = tk.StringVar(value="")
        tb.Label(frame, textvariable=self.status_var, bootstyle="info").pack(pady=20)
        
    def _build_analysis(self):
        frame = self.pages["Analysis"]
        tb.Label(frame, text="Dataset Analysis", font=("Helvetica", 20, "bold")).pack(pady=10)
        self.table_frame = tb.Frame(frame)
        self.table_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        self.stats_frame = tb.Frame(frame)
        self.stats_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
    def _build_visualizations(self):
        frame = self.pages["Visualizations"]
        tb.Label(frame, text="Data Visualizations", font=("Helvetica", 20, "bold")).pack(pady=10)
        controls = tb.Frame(frame)
        controls.pack(fill=tk.X, pady=5)
        self.viz_combo = tb.Combobox(controls, values=["Age Distribution", "Income Distribution", "Spending Score", "Correlation Heatmap"])
        self.viz_combo.pack(side=tk.LEFT, padx=10)
        self.viz_combo.set("Correlation Heatmap")
        tb.Button(controls, text="Show Plot", command=self._plot_visualization).pack(side=tk.LEFT)
        self.canvas_frame = tb.Frame(frame)
        self.canvas_frame.pack(fill=tk.BOTH, expand=True)
        
    def _build_kmeans(self):
        frame = self.pages["KMeans"]
        tb.Label(frame, text="K-Means Clustering Setup", font=("Helvetica", 20, "bold")).pack(pady=10)
        
        feat_frame = tb.LabelFrame(frame, text="Select Features for Clustering")
        feat_frame.pack(fill=tk.X, pady=10, padx=10)
        self.feature_listbox = tk.Listbox(feat_frame, selectmode=tk.MULTIPLE, height=5)
        self.feature_listbox.pack(fill=tk.X, padx=5, pady=5)
        tb.Button(feat_frame, text="Set Features", command=self._set_features).pack(pady=5)
        
        elbow_frame = tb.LabelFrame(frame, text="Elbow Method")
        elbow_frame.pack(fill=tk.X, pady=10, padx=10)
        tb.Button(elbow_frame, text="Run Elbow Method", command=self._run_elbow).pack(pady=5)
        self.elbow_canvas_frame = tb.Frame(elbow_frame, height=200)
        self.elbow_canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        train_frame = tb.LabelFrame(frame, text="Train Model")
        train_frame.pack(fill=tk.X, pady=10, padx=10)
        tb.Label(train_frame, text="Number of Clusters (k):").pack(side=tk.LEFT, padx=5)
        self.k_entry = tb.Entry(train_frame, width=5)
        self.k_entry.pack(side=tk.LEFT, padx=5)
        self.k_entry.insert(0, "5")
        tb.Button(train_frame, text="Train K-Means", command=self._train_model).pack(side=tk.LEFT, padx=10)
        
    def _build_results(self):
        frame = self.pages["Results"]
        tb.Label(frame, text="Clustering Results", font=("Helvetica", 20, "bold")).pack(pady=10)
        self.res_canvas_frame = tb.Frame(frame)
        self.res_canvas_frame.pack(fill=tk.BOTH, expand=True)
        controls = tb.Frame(frame)
        controls.pack(fill=tk.X, pady=10)
        tb.Button(controls, text="Export to CSV", bootstyle="success", command=self._export_results).pack(side=tk.LEFT, padx=10)
        self.insight_label = tb.Label(controls, text="Business Insights will appear here.")
        self.insight_label.pack(side=tk.LEFT, padx=10)
        
    def _build_prediction(self):
        frame = self.pages["Prediction"]
        tb.Label(frame, text="Predict Customer Segment", font=("Helvetica", 20, "bold")).pack(pady=20)
        self.pred_inputs_frame = tb.Frame(frame)
        self.pred_inputs_frame.pack(fill=tk.X, pady=10)
        tb.Button(frame, text="Predict Segment", command=self._predict_segment).pack(pady=20)
        self.pred_result_var = tk.StringVar(value="")
        tb.Label(frame, textvariable=self.pred_result_var, font=("Helvetica", 16, "bold"), bootstyle="success").pack(pady=10)
        
    def _build_about(self):
        frame = self.pages["About"]
        tb.Label(frame, text="About the Application", font=("Helvetica", 20, "bold")).pack(pady=20)
        tb.Label(frame, text="Customer Segmentation Tool v1.0", font=("Helvetica", 14)).pack(pady=5)
        tb.Label(frame, text="Developed using Python, Tkinter (ttkbootstrap), Pandas, and Scikit-Learn.").pack(pady=5)
        tb.Label(frame, text="Designed to help businesses group customers based on purchasing behavior.").pack(pady=5)

    def _handle_upload(self):
        filepath = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if filepath:
            success, msg = self.data_processor.load_data(filepath)
            self.status_var.set(msg)
            if success:
                self.upload_label.config(text=f"Loaded: {filepath.split('/')[-1]}")
                messagebox.showinfo("Success", "Dataset loaded successfully!")
            else:
                messagebox.showerror("Error", msg)

    def _refresh_analysis(self):
        for widget in self.table_frame.winfo_children():
            widget.destroy()
        for widget in self.stats_frame.winfo_children():
            widget.destroy()
            
        df = self.data_processor.get_data()
        if df is None:
            tb.Label(self.table_frame, text="Please upload a dataset first.").pack()
            return
            
        tb.Label(self.stats_frame, text="Descriptive Statistics", font=("Helvetica", 12, "bold")).pack()
        stats = self.data_processor.get_descriptive_stats()
        if stats is not None:
            cols = ["Metric"] + list(stats.columns)
            tv = ttk.Treeview(self.stats_frame, columns=cols, show="headings", height=5)
            for c in cols:
                tv.heading(c, text=c)
                tv.column(c, width=100)
            
            for index, row in stats.iterrows():
                tv.insert("", "end", values=[index] + list(row))
            tv.pack(fill=tk.X)

    def _refresh_visualizations(self):
        df = self.data_processor.get_data()
        if df is None:
            self.viz_combo.set("No data loaded")
        else:
            cols = self.data_processor.get_columns()
            options = ["Correlation Heatmap"]
            for col in cols:
                if df[col].dtype in ['int64', 'float64'] and col.lower() not in ['id', 'customerid']:
                    options.append(f"{col} Distribution")
            self.viz_combo['values'] = options

    def _plot_visualization(self):
        df = self.data_processor.get_data()
        if df is None:
            messagebox.showwarning("Warning", "Load data first.")
            return
            
        choice = self.viz_combo.get()
        if not choice: return
        
        for widget in self.canvas_frame.winfo_children():
            widget.destroy()
            
        fig = None
        if choice == "Correlation Heatmap":
            corr = self.data_processor.get_correlation_matrix()
            fig = self.visualizer.create_correlation_heatmap(corr)
        elif "Distribution" in choice:
            col = choice.replace(" Distribution", "")
            fig = self.visualizer.create_distribution_plot(df, col, f"{col} Distribution")
            
        if fig:
            canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _refresh_kmeans_page(self):
        self.feature_listbox.delete(0, tk.END)
        cols = self.data_processor.get_columns()
        for col in cols:
            self.feature_listbox.insert(tk.END, col)
            
    def _set_features(self):
        selection = self.feature_listbox.curselection()
        if len(selection) < 2:
            messagebox.showwarning("Warning", "Select at least 2 features.")
            return
            
        cols = self.data_processor.get_columns()
        self.selected_features = [cols[i] for i in selection]
        self.data_processor.set_features(self.selected_features)
        messagebox.showinfo("Features Set", f"Selected: {', '.join(self.selected_features)}")

    def _run_elbow(self):
        data = self.data_processor.get_feature_data()
        if data is None:
            messagebox.showwarning("Warning", "Set features first.")
            return
            
        success, res = self.ml_model.calculate_elbow(data)
        if success:
            for widget in self.elbow_canvas_frame.winfo_children():
                widget.destroy()
            fig = self.visualizer.create_elbow_plot(res)
            canvas = FigureCanvasTkAgg(fig, master=self.elbow_canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        else:
            messagebox.showerror("Error", res)

    def _train_model(self):
        data = self.data_processor.get_feature_data()
        if data is None:
            messagebox.showwarning("Warning", "Set features first.")
            return
            
        try:
            k = int(self.k_entry.get())
        except:
            messagebox.showwarning("Warning", "k must be an integer.")
            return
            
        success, labels = self.ml_model.train_kmeans(data, k)
        if success:
            self.data_processor.append_clusters(labels)
            messagebox.showinfo("Success", f"Model trained with {k} clusters.")
        else:
            messagebox.showerror("Error", labels)

    def _refresh_results(self):
        for widget in self.res_canvas_frame.winfo_children():
            widget.destroy()
            
        df = self.data_processor.get_data()
        if df is None or 'Cluster' not in df.columns:
            tb.Label(self.res_canvas_frame, text="Train the model first to see results.").pack()
            return
            
        centroids = self.ml_model.get_centroids()
        fig = self.visualizer.create_cluster_plot(df, self.selected_features, df['Cluster'], centroids)
        canvas = FigureCanvasTkAgg(fig, master=self.res_canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        n_clusters = self.ml_model.n_clusters
        self.insight_label.config(text=f"Data segmented into {n_clusters} clusters. See visualization above.")

    def _export_results(self):
        filepath = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV Files", "*.csv")])
        if filepath:
            success, msg = self.data_processor.export_data(filepath)
            if success:
                messagebox.showinfo("Success", msg)
            else:
                messagebox.showerror("Error", msg)

    def _refresh_prediction(self):
        for widget in self.pred_inputs_frame.winfo_children():
            widget.destroy()
            
        self.pred_entries = {}
        if not self.selected_features:
            tb.Label(self.pred_inputs_frame, text="Select features and train model first.").pack()
            return
            
        for feat in self.selected_features:
            frame = tb.Frame(self.pred_inputs_frame)
            frame.pack(fill=tk.X, pady=5)
            tb.Label(frame, text=feat, width=20).pack(side=tk.LEFT)
            entry = tb.Entry(frame)
            entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.pred_entries[feat] = entry

    def _predict_segment(self):
        if not hasattr(self, 'pred_entries') or not self.pred_entries:
            messagebox.showwarning("Warning", "No features to predict on.")
            return
            
        new_data = []
        for feat in self.selected_features:
            try:
                val = float(self.pred_entries[feat].get())
                new_data.append(val)
            except:
                messagebox.showerror("Error", f"Invalid input for {feat}")
                return
                
        success, res = self.ml_model.predict(new_data)
        if success:
            self.pred_result_var.set(f"Predicted Customer Segment: Cluster {res}")
        else:
            messagebox.showerror("Error", res)


if __name__ == "__main__":
    app = CustomerSegmentationApp()
    app.mainloop()
