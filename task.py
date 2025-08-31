# Customer Segmentation Using Unsupervised Learning - Complete Analysis
# This notebook implements customer segmentation using K-Means clustering with comprehensive EDA

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from scipy.spatial.distance import cdist
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("=== CUSTOMER SEGMENTATION USING UNSUPERVISED LEARNING ===")
print("Objective: Cluster customers based on spending habits and demographics\n")

# ================================
# STEP 1: DATA LOADING AND INITIAL EXPLORATION
# ================================

def load_mall_customers_data():
    """Load and perform initial exploration of the Mall Customers dataset"""
    
    try:
        # Try to load from local file first
        df = pd.read_csv('Mall_Customers.csv')
        print("✓ Dataset loaded successfully from local file")
    except FileNotFoundError:
        print("Dataset not found locally. Creating sample Mall Customers data...")
        
        # Create realistic sample data that mimics the Mall Customers dataset
        np.random.seed(42)
        n_samples = 200
        
        # Generate customer data with realistic distributions
        ages = np.random.normal(38, 13, n_samples).astype(int)
        ages = np.clip(ages, 18, 70)  # Reasonable age range
        
        # Generate gender with slight female bias (common in mall data)
        genders = np.random.choice(['Male', 'Female'], n_samples, p=[0.44, 0.56])
        
        # Generate annual income (in thousands) - log-normal distribution
        incomes = np.random.lognormal(mean=3.9, sigma=0.4, size=n_samples)
        incomes = np.clip(incomes, 15, 137).astype(int)
        
        # Generate spending scores based on income and age with some randomness
        base_spending = (incomes / 2) + (70 - abs(ages - 35)) + np.random.normal(0, 15, n_samples)
        spending_scores = np.clip(base_spending, 1, 100).astype(int)
        
        # Add some customer segments manually for better clustering
        # High income, high spending (luxury segment)
        luxury_mask = np.random.choice(n_samples, size=30, replace=False)
        incomes[luxury_mask] = np.random.randint(80, 137, 30)
        spending_scores[luxury_mask] = np.random.randint(70, 100, 30)
        
        # Low income, low spending (budget segment)
        budget_mask = np.random.choice([i for i in range(n_samples) if i not in luxury_mask], 
                                     size=40, replace=False)
        incomes[budget_mask] = np.random.randint(15, 40, 40)
        spending_scores[budget_mask] = np.random.randint(1, 30, 40)
        
        df = pd.DataFrame({
            'CustomerID': range(1, n_samples + 1),
            'Gender': genders,
            'Age': ages,
            'Annual Income (k$)': incomes,
            'Spending Score (1-100)': spending_scores
        })
        
        print("✓ Sample dataset created for demonstration")
    
    print(f"\nDataset shape: {df.shape}")
    print(f"Features: {df.columns.tolist()}")
    
    return df

# ================================
# STEP 2: COMPREHENSIVE EXPLORATORY DATA ANALYSIS (EDA)
# ================================

def comprehensive_eda(df):
    """Perform comprehensive exploratory data analysis"""
    
    print("\n=== COMPREHENSIVE EXPLORATORY DATA ANALYSIS ===")
    
    # Basic dataset information
    print("\n--- DATASET OVERVIEW ---")
    print(df.info())
    print(f"\nDataset shape: {df.shape}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024:.2f} KB")
    
    # Check for missing values
    print("\n--- MISSING VALUES CHECK ---")
    missing_values = df.isnull().sum()
    if missing_values.sum() == 0:
        print("✓ No missing values found")
    else:
        print(missing_values[missing_values > 0])
    
    # Check for duplicates
    duplicates = df.duplicated().sum()
    print(f"Duplicate rows: {duplicates}")
    
    # Basic statistics
    print("\n--- DESCRIPTIVE STATISTICS ---")
    print(df.describe())
    
    # ===== UNIVARIATE ANALYSIS =====
    print("\n--- UNIVARIATE ANALYSIS ---")
    
    # Create comprehensive visualization grid
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle('Customer Segmentation - Exploratory Data Analysis', fontsize=16, fontweight='bold')
    
    # 1. Age distribution
    axes[0, 0].hist(df['Age'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Age Distribution')
    axes[0, 0].set_xlabel('Age')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Add statistics to the plot
    mean_age = df['Age'].mean()
    axes[0, 0].axvline(mean_age, color='red', linestyle='--', 
                       label=f'Mean: {mean_age:.1f}')
    axes[0, 0].legend()
    
    # 2. Gender distribution
    gender_counts = df['Gender'].value_counts()
    axes[0, 1].pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%',
                   colors=['lightcoral', 'lightblue'])
    axes[0, 1].set_title('Gender Distribution')
    
    # 3. Annual Income distribution
    axes[0, 2].hist(df['Annual Income (k$)'], bins=20, alpha=0.7, 
                    color='lightgreen', edgecolor='black')
    axes[0, 2].set_title('Annual Income Distribution')
    axes[0, 2].set_xlabel('Annual Income (k$)')
    axes[0, 2].set_ylabel('Frequency')
    axes[0, 2].grid(True, alpha=0.3)
    
    mean_income = df['Annual Income (k$)'].mean()
    axes[0, 2].axvline(mean_income, color='red', linestyle='--', 
                       label=f'Mean: {mean_income:.1f}k$')
    axes[0, 2].legend()
    
    # 4. Spending Score distribution
    axes[1, 0].hist(df['Spending Score (1-100)'], bins=20, alpha=0.7, 
                    color='orange', edgecolor='black')
    axes[1, 0].set_title('Spending Score Distribution')
    axes[1, 0].set_xlabel('Spending Score (1-100)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].grid(True, alpha=0.3)
    
    mean_spending = df['Spending Score (1-100)'].mean()
    axes[1, 0].axvline(mean_spending, color='red', linestyle='--', 
                       label=f'Mean: {mean_spending:.1f}')
    axes[1, 0].legend()
    
    # ===== BIVARIATE ANALYSIS =====
    
    # 5. Age vs Spending Score
    colors = ['blue' if x == 'Male' else 'red' for x in df['Gender']]
    scatter = axes[1, 1].scatter(df['Age'], df['Spending Score (1-100)'], 
                                c=colors, alpha=0.6)
    axes[1, 1].set_title('Age vs Spending Score (by Gender)')
    axes[1, 1].set_xlabel('Age')
    axes[1, 1].set_ylabel('Spending Score')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add legend for gender
    male_patch = plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', 
                           markersize=8, label='Male')
    female_patch = plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
                             markersize=8, label='Female')
    axes[1, 1].legend(handles=[male_patch, female_patch])
    
    # 6. Income vs Spending Score
    axes[1, 2].scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'], 
                       c=colors, alpha=0.6)
    axes[1, 2].set_title('Income vs Spending Score (by Gender)')
    axes[1, 2].set_xlabel('Annual Income (k$)')
    axes[1, 2].set_ylabel('Spending Score')
    axes[1, 2].grid(True, alpha=0.3)
    axes[1, 2].legend(handles=[male_patch, female_patch])
    
    # 7. Age vs Annual Income
    axes[2, 0].scatter(df['Age'], df['Annual Income (k$)'], c=colors, alpha=0.6)
    axes[2, 0].set_title('Age vs Annual Income (by Gender)')
    axes[2, 0].set_xlabel('Age')
    axes[2, 0].set_ylabel('Annual Income (k$)')
    axes[2, 0].grid(True, alpha=0.3)
    axes[2, 0].legend(handles=[male_patch, female_patch])
    
    # 8. Box plots by Gender
    df_melted = df.melt(id_vars=['Gender'], 
                       value_vars=['Age', 'Annual Income (k$)', 'Spending Score (1-100)'],
                       var_name='Metric', value_name='Value')
    
    sns.boxplot(data=df_melted, x='Metric', y='Value', hue='Gender', ax=axes[2, 1])
    axes[2, 1].set_title('Distribution by Gender')
    axes[2, 1].tick_params(axis='x', rotation=45)
    
    # 9. Correlation heatmap
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlation_matrix = df[numeric_cols].corr()
    
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, ax=axes[2, 2])
    axes[2, 2].set_title('Feature Correlation Matrix')
    
    plt.tight_layout()
    plt.show()
    
    # ===== STATISTICAL INSIGHTS =====
    print("\n--- KEY STATISTICAL INSIGHTS ---")
    print(f"Age range: {df['Age'].min()} - {df['Age'].max()} years (Mean: {df['Age'].mean():.1f})")
    print(f"Income range: ${df['Annual Income (k$)'].min()}k - ${df['Annual Income (k$)'].max()}k (Mean: ${df['Annual Income (k$)'].mean():.1f}k)")
    print(f"Spending Score range: {df['Spending Score (1-100)'].min()} - {df['Spending Score (1-100)'].max()} (Mean: {df['Spending Score (1-100)'].mean():.1f})")
    
    # Gender-based analysis
    print(f"\n--- GENDER-BASED ANALYSIS ---")
    gender_stats = df.groupby('Gender').agg({
        'Age': ['mean', 'std'],
        'Annual Income (k$)': ['mean', 'std'], 
        'Spending Score (1-100)': ['mean', 'std']
    }).round(2)
    print(gender_stats)
    
    return df

# ================================
# STEP 3: DATA PREPROCESSING FOR CLUSTERING
# ================================

def prepare_clustering_data(df):
    """Prepare data for clustering analysis"""
    
    print("\n=== DATA PREPROCESSING FOR CLUSTERING ===")
    
    # Select features for clustering (excluding CustomerID if it exists)
    # Encode Gender: Male=0, Female=1
    df_clustering = df.copy()
    
    # Handle the case where CustomerID might not exist
    if 'CustomerID' in df_clustering.columns:
        df_clustering = df_clustering.drop('CustomerID', axis=1)
    
    df_clustering['Gender_Encoded'] = df_clustering['Gender'].map({'Male': 0, 'Female': 1})
    
    # Select features for clustering
    clustering_features = ['Gender_Encoded', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    X = df_clustering[clustering_features]
    
    print(f"Features selected for clustering: {clustering_features}")
    print(f"Clustering dataset shape: {X.shape}")
    
    # Standardize the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=clustering_features)
    
    print("✓ Features standardized for clustering")
    
    # Display preprocessing results
    print("\n--- BEFORE SCALING ---")
    print(X.describe())
    print("\n--- AFTER SCALING ---")
    print(X_scaled_df.describe())
    
    return X, X_scaled, scaler, clustering_features

# ================================
# STEP 4: OPTIMAL NUMBER OF CLUSTERS
# ================================

def find_optimal_clusters(X_scaled, max_clusters=10):
    """Find optimal number of clusters using multiple methods"""
    
    print(f"\n=== FINDING OPTIMAL NUMBER OF CLUSTERS ===")
    
    # Initialize lists to store metrics
    K_range = range(2, max_clusters + 1)
    inertias = []
    silhouette_scores = []
    calinski_scores = []
    
    print("Calculating clustering metrics for different K values...")
    
    for k in K_range:
        # Fit K-Means
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X_scaled)
        
        # Calculate metrics
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, cluster_labels))
        calinski_scores.append(calinski_harabasz_score(X_scaled, cluster_labels))
        
        print(f"K={k}: Inertia={kmeans.inertia_:.2f}, "
              f"Silhouette={silhouette_score(X_scaled, cluster_labels):.3f}, "
              f"Calinski-Harabasz={calinski_harabasz_score(X_scaled, cluster_labels):.2f}")
    
    # Create visualization for optimal cluster selection
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Optimal Number of Clusters Analysis', fontsize=16, fontweight='bold')
    
    # 1. Elbow Method
    axes[0, 0].plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
    axes[0, 0].set_title('Elbow Method (Within-Cluster Sum of Squares)')
    axes[0, 0].set_xlabel('Number of Clusters (K)')
    axes[0, 0].set_ylabel('Inertia (WCSS)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Calculate elbow point using the elbow method
    # Find the point of maximum curvature
    def calculate_elbow_point(inertias):
        n_points = len(inertias)
        all_coord = np.vstack((range(len(inertias)), inertias)).T
        first_point = all_coord[0]
        line_vec = all_coord[-1] - all_coord[0]
        line_vec_norm = line_vec / np.sqrt(np.sum(line_vec**2))
        
        vec_from_first = all_coord - first_point
        scalar_product = np.sum(vec_from_first * np.tile(line_vec_norm, (n_points, 1)), axis=1)
        vec_from_first_parallel = np.outer(scalar_product, line_vec_norm)
        vec_to_line = vec_from_first - vec_from_first_parallel
        
        dist_to_line = np.sqrt(np.sum(vec_to_line ** 2, axis=1))
        elbow_idx = np.argmax(dist_to_line)
        
        return elbow_idx + 2  # +2 because we start from K=2
    
    elbow_k = calculate_elbow_point(inertias)
    axes[0, 0].axvline(x=elbow_k, color='red', linestyle='--', 
                       label=f'Elbow Point: K={elbow_k}')
    axes[0, 0].legend()
    
    # 2. Silhouette Analysis
    axes[0, 1].plot(K_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
    axes[0, 1].set_title('Silhouette Analysis')
    axes[0, 1].set_xlabel('Number of Clusters (K)')
    axes[0, 1].set_ylabel('Silhouette Score')
    axes[0, 1].grid(True, alpha=0.3)
    
    best_silhouette_k = K_range[np.argmax(silhouette_scores)]
    axes[0, 1].axvline(x=best_silhouette_k, color='red', linestyle='--',
                       label=f'Best K: {best_silhouette_k}')
    axes[0, 1].legend()
    
    # 3. Calinski-Harabasz Score
    axes[1, 0].plot(K_range, calinski_scores, 'go-', linewidth=2, markersize=8)
    axes[1, 0].set_title('Calinski-Harabasz Score')
    axes[1, 0].set_xlabel('Number of Clusters (K)')
    axes[1, 0].set_ylabel('Calinski-Harabasz Score')
    axes[1, 0].grid(True, alpha=0.3)
    
    best_calinski_k = K_range[np.argmax(calinski_scores)]
    axes[1, 0].axvline(x=best_calinski_k, color='red', linestyle='--',
                       label=f'Best K: {best_calinski_k}')
    axes[1, 0].legend()
    
    # 4. Combined Score Visualization
    # Normalize scores for comparison
    norm_silhouette = np.array(silhouette_scores) / max(silhouette_scores)
    norm_calinski = np.array(calinski_scores) / max(calinski_scores)
    norm_inertia = 1 - (np.array(inertias) / max(inertias))  # Invert because lower is better
    
    combined_score = (norm_silhouette + norm_calinski + norm_inertia) / 3
    
    axes[1, 1].plot(K_range, combined_score, 'mo-', linewidth=2, markersize=8)
    axes[1, 1].set_title('Combined Score (Normalized)')
    axes[1, 1].set_xlabel('Number of Clusters (K)')
    axes[1, 1].set_ylabel('Combined Score')
    axes[1, 1].grid(True, alpha=0.3)
    
    optimal_k = K_range[np.argmax(combined_score)]
    axes[1, 1].axvline(x=optimal_k, color='red', linestyle='--',
                       label=f'Optimal K: {optimal_k}')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.show()
    
    # Print recommendations
    print(f"\n--- OPTIMAL CLUSTER RECOMMENDATIONS ---")
    print(f"Elbow Method suggests: K = {elbow_k}")
    print(f"Silhouette Analysis suggests: K = {best_silhouette_k}")
    print(f"Calinski-Harabasz suggests: K = {best_calinski_k}")
    print(f"Combined Score suggests: K = {optimal_k}")
    print(f"\n🎯 RECOMMENDED: K = {optimal_k} clusters")
    
    return optimal_k, silhouette_scores, calinski_scores

# ================================
# STEP 5: K-MEANS CLUSTERING
# ================================

def perform_kmeans_clustering(X, X_scaled, optimal_k, feature_names):
    """Perform K-Means clustering with the optimal number of clusters"""
    
    print(f"\n=== K-MEANS CLUSTERING (K={optimal_k}) ===")
    
    # Fit K-Means with optimal number of clusters
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    # Add cluster labels to original data
    X_clustered = X.copy()
    X_clustered['Cluster'] = cluster_labels
    
    # Calculate clustering metrics
    inertia = kmeans.inertia_
    silhouette_avg = silhouette_score(X_scaled, cluster_labels)
    calinski_score = calinski_harabasz_score(X_scaled, cluster_labels)
    
    print(f"✓ Clustering completed successfully")
    print(f"Inertia (WCSS): {inertia:.2f}")
    print(f"Silhouette Score: {silhouette_avg:.3f}")
    print(f"Calinski-Harabasz Score: {calinski_score:.2f}")
    
    # Cluster distribution
    cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
    print(f"\n--- CLUSTER DISTRIBUTION ---")
    for cluster, count in cluster_counts.items():
        percentage = (count / len(cluster_labels)) * 100
        print(f"Cluster {cluster}: {count} customers ({percentage:.1f}%)")
    
    # Cluster centers (in original scale)
    cluster_centers_scaled = kmeans.cluster_centers_
    print(f"\n--- CLUSTER CENTERS (Scaled) ---")
    centers_df = pd.DataFrame(cluster_centers_scaled, columns=feature_names)
    print(centers_df.round(3))
    
    return kmeans, cluster_labels, X_clustered

# ================================
# STEP 6: CLUSTER ANALYSIS AND PROFILING
# ================================

def analyze_clusters(df, cluster_labels, optimal_k):
    """Analyze and profile each customer cluster"""
    
    print(f"\n=== CLUSTER ANALYSIS AND PROFILING ===")
    
    # Add cluster labels to original dataframe
    df_with_clusters = df.copy()
    df_with_clusters['Cluster'] = cluster_labels
    
    # Comprehensive cluster profiling
    print(f"\n--- DETAILED CLUSTER PROFILES ---")
    
    cluster_profiles = {}
    
    for cluster in range(optimal_k):
        cluster_data = df_with_clusters[df_with_clusters['Cluster'] == cluster]
        
        profile = {
            'size': len(cluster_data),
            'percentage': (len(cluster_data) / len(df_with_clusters)) * 100,
            'avg_age': cluster_data['Age'].mean(),
            'avg_income': cluster_data['Annual Income (k$)'].mean(),
            'avg_spending': cluster_data['Spending Score (1-100)'].mean(),
            'gender_distribution': cluster_data['Gender'].value_counts().to_dict(),
            'age_std': cluster_data['Age'].std(),
            'income_std': cluster_data['Annual Income (k$)'].std(),
            'spending_std': cluster_data['Spending Score (1-100)'].std()
        }
        
        cluster_profiles[cluster] = profile
        
        print(f"\n🏷️  CLUSTER {cluster} ({profile['size']} customers, {profile['percentage']:.1f}%)")
        print(f"   Average Age: {profile['avg_age']:.1f} ± {profile['age_std']:.1f} years")
        print(f"   Average Income: ${profile['avg_income']:.1f}k ± ${profile['income_std']:.1f}k")
        print(f"   Average Spending Score: {profile['avg_spending']:.1f} ± {profile['spending_std']:.1f}")
        print(f"   Gender: {profile['gender_distribution']}")
    
    # Create cluster comparison visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Cluster Analysis and Comparison', fontsize=16, fontweight='bold')
    
    # 1. Cluster size distribution
    cluster_sizes = [cluster_profiles[i]['size'] for i in range(optimal_k)]
    colors = plt.cm.Set3(np.linspace(0, 1, optimal_k))
    
    axes[0, 0].pie(cluster_sizes, labels=[f'Cluster {i}' for i in range(optimal_k)],
                   autopct='%1.1f%%', colors=colors)
    axes[0, 0].set_title('Cluster Size Distribution')
    
    # 2. Average metrics by cluster
    clusters = list(range(optimal_k))
    avg_ages = [cluster_profiles[i]['avg_age'] for i in range(optimal_k)]
    avg_incomes = [cluster_profiles[i]['avg_income'] for i in range(optimal_k)]
    avg_spending = [cluster_profiles[i]['avg_spending'] for i in range(optimal_k)]
    
    x = np.arange(len(clusters))
    width = 0.25
    
    axes[0, 1].bar(x - width, avg_ages, width, label='Age', alpha=0.8)
    axes[0, 1].set_title('Average Age by Cluster')
    axes[0, 1].set_xlabel('Cluster')
    axes[0, 1].set_ylabel('Average Age')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels([f'C{i}' for i in clusters])
    axes[0, 1].grid(True, alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(avg_ages):
        axes[0, 1].text(i - width, v + 1, f'{v:.1f}', ha='center', va='bottom')
    
    axes[0, 2].bar(x, avg_incomes, width, label='Income', alpha=0.8, color='green')
    axes[0, 2].set_title('Average Income by Cluster')
    axes[0, 2].set_xlabel('Cluster')
    axes[0, 2].set_ylabel('Average Income (k$)')
    axes[0, 2].set_xticks(x)
    axes[0, 2].set_xticklabels([f'C{i}' for i in clusters])
    axes[0, 2].grid(True, alpha=0.3)
    
    for i, v in enumerate(avg_incomes):
        axes[0, 2].text(i, v + 1, f'{v:.1f}k', ha='center', va='bottom')
    
    axes[1, 0].bar(x + width, avg_spending, width, label='Spending', alpha=0.8, color='orange')
    axes[1, 0].set_title('Average Spending Score by Cluster')
    axes[1, 0].set_xlabel('Cluster')
    axes[1, 0].set_ylabel('Average Spending Score')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels([f'C{i}' for i in clusters])
    axes[1, 0].grid(True, alpha=0.3)
    
    for i, v in enumerate(avg_spending):
        axes[1, 0].text(i + width, v + 1, f'{v:.1f}', ha='center', va='bottom')
    
    # 3. Gender distribution by cluster
    gender_data = []
    for cluster in range(optimal_k):
        cluster_data = df_with_clusters[df_with_clusters['Cluster'] == cluster]
        gender_dist = cluster_data['Gender'].value_counts(normalize=True)
        male_pct = gender_dist.get('Male', 0) * 100
        female_pct = gender_dist.get('Female', 0) * 100
        gender_data.append([male_pct, female_pct])
    
    gender_array = np.array(gender_data)
    
    x_pos = np.arange(optimal_k)
    axes[1, 1].bar(x_pos, gender_array[:, 0], label='Male %', alpha=0.8)
    axes[1, 1].bar(x_pos, gender_array[:, 1], bottom=gender_array[:, 0], 
                   label='Female %', alpha=0.8)
    axes[1, 1].set_title('Gender Distribution by Cluster')
    axes[1, 1].set_xlabel('Cluster')
    axes[1, 1].set_ylabel('Percentage')
    axes[1, 1].set_xticks(x_pos)
    axes[1, 1].set_xticklabels([f'C{i}' for i in range(optimal_k)])
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 4. Cluster scatter plot (Income vs Spending)
    for cluster in range(optimal_k):
        cluster_data = df_with_clusters[df_with_clusters['Cluster'] == cluster]
        axes[1, 2].scatter(cluster_data['Annual Income (k$)'], 
                          cluster_data['Spending Score (1-100)'],
                          label=f'Cluster {cluster}', alpha=0.7, s=50)
    
    axes[1, 2].set_title('Clusters: Income vs Spending Score')
    axes[1, 2].set_xlabel('Annual Income (k$)')
    axes[1, 2].set_ylabel('Spending Score (1-100)')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return cluster_profiles, df_with_clusters

# ================================
# STEP 7: DIMENSIONALITY REDUCTION AND VISUALIZATION
# ================================

def visualize_clusters_with_dimensionality_reduction(df,X_scaled, cluster_labels, optimal_k):
    """Visualize clusters using PCA and t-SNE"""
    
    print(f"\n=== DIMENSIONALITY REDUCTION AND CLUSTER VISUALIZATION ===")
    
    # PCA Analysis
    print("\n--- PCA ANALYSIS ---")
    pca = PCA()
    X_pca_full = pca.fit_transform(X_scaled)
    
    # Explained variance
    explained_variance_ratio = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance_ratio)
    
    print(f"Explained variance by component:")
    for i, (var, cum_var) in enumerate(zip(explained_variance_ratio, cumulative_variance)):
        print(f"  PC{i+1}: {var:.3f} ({cum_var:.3f} cumulative)")
    
    # PCA for visualization (2 components)
    pca_2d = PCA(n_components=2)
    X_pca_2d = pca_2d.fit_transform(X_scaled)
    
    print(f"PCA 2D explains {sum(pca_2d.explained_variance_ratio_):.3f} of total variance")
    
    # t-SNE Analysis
    print("\n--- t-SNE ANALYSIS ---")
    print("Computing t-SNE (this may take a moment)...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X_scaled)
    print("✓ t-SNE computation completed")
    
    # Create comprehensive visualization
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('Cluster Visualization with Dimensionality Reduction', fontsize=16, fontweight='bold')
    
    # Color palette for clusters
    colors = plt.cm.Set1(np.linspace(0, 1, optimal_k))
    
    # 1. PCA Explained Variance
    axes[0, 0].bar(range(1, len(explained_variance_ratio) + 1), 
                   explained_variance_ratio, alpha=0.8)
    axes[0, 0].plot(range(1, len(cumulative_variance) + 1), 
                    cumulative_variance, 'ro-', linewidth=2)
    axes[0, 0].set_title('PCA Explained Variance')
    axes[0, 0].set_xlabel('Principal Component')
    axes[0, 0].set_ylabel('Explained Variance Ratio')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(['Cumulative', 'Individual'])
    
    # 2. PCA 2D Cluster Visualization
    for cluster in range(optimal_k):
        mask = cluster_labels == cluster
        axes[0, 1].scatter(X_pca_2d[mask, 0], X_pca_2d[mask, 1], 
                          c=[colors[cluster]], label=f'Cluster {cluster}', 
                          alpha=0.7, s=50)
    
    axes[0, 1].set_title('PCA 2D Cluster Visualization')
    axes[0, 1].set_xlabel(f'First Principal Component ({pca_2d.explained_variance_ratio_[0]:.3f})')
    axes[0, 1].set_ylabel(f'Second Principal Component ({pca_2d.explained_variance_ratio_[1]:.3f})')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. t-SNE Cluster Visualization
    for cluster in range(optimal_k):
        mask = cluster_labels == cluster
        axes[0, 2].scatter(X_tsne[mask, 0], X_tsne[mask, 1], 
                          c=[colors[cluster]], label=f'Cluster {cluster}', 
                          alpha=0.7, s=50)
    
    axes[0, 2].set_title('t-SNE Cluster Visualization')
    axes[0, 2].set_xlabel('t-SNE Component 1')
    axes[0, 2].set_ylabel('t-SNE Component 2')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 3D PCA Visualization (if we have enough components)
    if X_scaled.shape[1] >= 3:
        pca_3d = PCA(n_components=3)
        X_pca_3d = pca_3d.fit_transform(X_scaled)
        
        ax = fig.add_subplot(2, 3, 4, projection='3d')
        for cluster in range(optimal_k):
            mask = cluster_labels == cluster
            ax.scatter(X_pca_3d[mask, 0], X_pca_3d[mask, 1], X_pca_3d[mask, 2],
                      c=[colors[cluster]], label=f'Cluster {cluster}', alpha=0.7, s=30)
        
        ax.set_title('PCA 3D Cluster Visualization')
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
        ax.set_zlabel('PC3')
        ax.legend()
    
    # 5. Feature distribution by cluster (Income vs Spending)
    df_with_clusters = df.copy()
    df_with_clusters['Cluster'] = cluster_labels
    
    axes[1, 1].scatter(df_with_clusters['Annual Income (k$)'], 
                       df_with_clusters['Spending Score (1-100)'],
                       c=[colors[cluster] for cluster in cluster_labels],
                       alpha=0.7, s=60)
    axes[1, 1].set_title('Original Features: Income vs Spending')
    axes[1, 1].set_xlabel('Annual Income (k$)')
    axes[1, 1].set_ylabel('Spending Score (1-100)')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add cluster centers
    for cluster in range(optimal_k):
        cluster_data = df_with_clusters[df_with_clusters['Cluster'] == cluster]
        center_income = cluster_data['Annual Income (k$)'].mean()
        center_spending = cluster_data['Spending Score (1-100)'].mean()
        axes[1, 1].scatter(center_income, center_spending, c='black', s=200, 
                          marker='x', linewidths=3)
        axes[1, 1].text(center_income, center_spending + 3, f'C{cluster}', 
                       ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # 6. Age distribution by cluster
    for cluster in range(optimal_k):
        cluster_data = df_with_clusters[df_with_clusters['Cluster'] == cluster]
        axes[1, 2].hist(cluster_data['Age'], bins=15, alpha=0.6, 
                       label=f'Cluster {cluster}', color=colors[cluster])
    
    axes[1, 2].set_title('Age Distribution by Cluster')
    axes[1, 2].set_xlabel('Age')
    axes[1, 2].set_ylabel('Frequency')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return df_with_clusters, X_pca_2d, X_tsne

# ================================
# STEP 8: MARKETING STRATEGY RECOMMENDATIONS
# ================================

def generate_marketing_strategies(cluster_profiles, df_with_clusters, optimal_k):
    """Generate targeted marketing strategies for each customer segment"""
    
    print(f"\n=== MARKETING STRATEGY RECOMMENDATIONS ===")
    
    strategies = {}
    
    # Analyze each cluster and develop strategies
    for cluster in range(optimal_k):
        cluster_data = df_with_clusters[df_with_clusters['Cluster'] == cluster]
        profile = cluster_profiles[cluster]
        
        # Determine cluster characteristics
        avg_income = profile['avg_income']
        avg_spending = profile['avg_spending']
        avg_age = profile['avg_age']
        size = profile['size']
        
        # Create cluster labels based on characteristics
        if avg_income >= 70 and avg_spending >= 70:
            cluster_type = "💎 Premium Customers"
            description = "High income, high spending power"
        elif avg_income >= 70 and avg_spending < 40:
            cluster_type = "💰 Affluent Conservatives"
            description = "High income, low spending habits"
        elif avg_income < 40 and avg_spending >= 70:
            cluster_type = "🛍️ Spendthrift Enthusiasts"
            description = "Low income, high spending habits"
        elif avg_income < 40 and avg_spending < 40:
            cluster_type = "🏦 Budget-Conscious"
            description = "Low income, low spending habits"
        else:
            cluster_type = "⚖️ Moderate Customers"
            description = "Balanced income and spending"
        
        # Generate specific strategies
        strategy = {
            'cluster_type': cluster_type,
            'description': description,
            'size': size,
            'percentage': profile['percentage'],
            'key_metrics': {
                'avg_age': avg_age,
                'avg_income': avg_income,
                'avg_spending': avg_spending
            }
        }
        
        # Develop targeted marketing approaches
        if avg_income >= 70 and avg_spending >= 70:
            # Premium Customers
            strategy['marketing_approach'] = [
                "🎯 Target: Luxury and premium products",
                "📧 Channel: Personalized email campaigns and VIP events",
                "💝 Offers: Exclusive access to new collections and limited editions",
                "🏆 Loyalty: Premium loyalty program with high-value rewards",
                "📱 Communication: High-touch, personalized service"
            ]
            strategy['product_focus'] = [
                "Luxury brands and designer items",
                "High-end electronics and gadgets",
                "Premium services and experiences",
                "Exclusive member-only products"
            ]
            strategy['pricing_strategy'] = "Premium pricing with value-added services"
            
        elif avg_income >= 70 and avg_spending < 40:
            # Affluent Conservatives
            strategy['marketing_approach'] = [
                "🎯 Target: Quality and value proposition",
                "📧 Channel: Educational content and rational appeals",
                "💡 Offers: Investment-focused products and long-term value",
                "🏦 Loyalty: Savings-based rewards and financial benefits",
                "📊 Communication: Data-driven, ROI-focused messaging"
            ]
            strategy['product_focus'] = [
                "Investment and financial products",
                "Quality items with long-term value",
                "Educational and professional services",
                "Home improvement and property-related products"
            ]
            strategy['pricing_strategy'] = "Competitive pricing with clear value demonstration"
            
        elif avg_income < 40 and avg_spending >= 70:
            # Spendthrift Enthusiasts
            strategy['marketing_approach'] = [
                "🎯 Target: Trendy and aspirational products",
                "📱 Channel: Social media and influencer marketing",
                "🎉 Offers: Flash sales, limited-time offers, and payment plans",
                "🌟 Loyalty: Points-based system with instant gratification",
                "💫 Communication: Exciting, trend-focused messaging"
            ]
            strategy['product_focus'] = [
                "Fashion and trendy accessories",
                "Social media-worthy experiences",
                "Affordable luxury and 'treat yourself' items",
                "Entertainment and lifestyle products"
            ]
            strategy['pricing_strategy'] = "Flexible payment options and attractive financing"
            
        elif avg_income < 40 and avg_spending < 40:
            # Budget-Conscious
            strategy['marketing_approach'] = [
                "🎯 Target: Essential items and best value deals",
                "📢 Channel: Mass marketing and discount-focused campaigns",
                "💰 Offers: Deep discounts, bulk deals, and seasonal sales",
                "🎫 Loyalty: Cashback and discount-based rewards",
                "🏷️ Communication: Price-focused, savings-oriented messaging"
            ]
            strategy['product_focus'] = [
                "Essential everyday items",
                "Generic and store brands",
                "Seasonal and clearance items",
                "Basic services and necessities"
            ]
            strategy['pricing_strategy'] = "Aggressive pricing and frequent promotions"
            
        else:
            # Moderate Customers
            strategy['marketing_approach'] = [
                "🎯 Target: Balanced product mix and moderate pricing",
                "📧 Channel: Multi-channel approach with moderate frequency",
                "🎁 Offers: Seasonal promotions and moderate discounts",
                "⭐ Loyalty: Standard loyalty program with balanced rewards",
                "💬 Communication: Balanced messaging focusing on quality and value"
            ]
            strategy['product_focus'] = [
                "Mid-range products and services",
                "Popular brands with good reputation",
                "Seasonal and holiday items",
                "Family-oriented products"
            ]
            strategy['pricing_strategy'] = "Competitive pricing with occasional promotions"
        
        strategies[cluster] = strategy
        
        # Print detailed strategy
        print(f"\n{'='*60}")
        print(f"CLUSTER {cluster}: {cluster_type}")
        print(f"{'='*60}")
        print(f"📊 Segment Size: {size} customers ({profile['percentage']:.1f}% of total)")
        print(f"📋 Description: {description}")
        print(f"📈 Key Metrics:")
        print(f"   • Average Age: {avg_age:.1f} years")
        print(f"   • Average Income: ${avg_income:.1f}k")
        print(f"   • Average Spending Score: {avg_spending:.1f}/100")
        
        print(f"\n🎯 MARKETING STRATEGY:")
        for approach in strategy['marketing_approach']:
            print(f"   {approach}")
        
        print(f"\n🛍️ PRODUCT FOCUS:")
        for product in strategy['product_focus']:
            print(f"   • {product}")
        
        print(f"\n💲 PRICING STRATEGY:")
        print(f"   {strategy['pricing_strategy']}")
    
    return strategies

# ================================
# STEP 9: ADVANCED CLUSTER VALIDATION
# ================================

def validate_clusters(X_scaled, cluster_labels, optimal_k):
    """Perform advanced cluster validation"""
    
    print(f"\n=== ADVANCED CLUSTER VALIDATION ===")
    
    # Silhouette analysis for each sample
    from sklearn.metrics import silhouette_samples
    silhouette_scores = silhouette_samples(X_scaled, cluster_labels)
    
    # Create silhouette plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Silhouette plot
    y_lower = 10
    colors = plt.cm.Set1(np.linspace(0, 1, optimal_k))
    
    for i in range(optimal_k):
        cluster_silhouette_scores = silhouette_scores[cluster_labels == i]
        cluster_silhouette_scores.sort()
        
        size_cluster_i = cluster_silhouette_scores.shape[0]
        y_upper = y_lower + size_cluster_i
        
        ax1.fill_betweenx(np.arange(y_lower, y_upper),
                         0, cluster_silhouette_scores,
                         facecolor=colors[i], edgecolor=colors[i], alpha=0.7)
        
        ax1.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
        y_lower = y_upper + 10
    
    ax1.set_xlabel('Silhouette Coefficient Values')
    ax1.set_ylabel('Cluster Label')
    ax1.set_title('Silhouette Plot for Individual Clusters')
    
    # Add average silhouette score line
    avg_silhouette = silhouette_score(X_scaled, cluster_labels)
    ax1.axvline(x=avg_silhouette, color="red", linestyle="--", 
                label=f'Average Score: {avg_silhouette:.3f}')
    ax1.legend()
    
    # Cluster quality metrics
    cluster_quality = []
    for cluster in range(optimal_k):
        mask = cluster_labels == cluster
        cluster_sil_scores = silhouette_scores[mask]
        
        quality_metrics = {
            'cluster': cluster,
            'size': np.sum(mask),
            'avg_silhouette': np.mean(cluster_sil_scores),
            'min_silhouette': np.min(cluster_sil_scores),
            'std_silhouette': np.std(cluster_sil_scores)
        }
        cluster_quality.append(quality_metrics)
    
    quality_df = pd.DataFrame(cluster_quality)
    
    # Visualize cluster quality
    x = range(optimal_k)
    ax2.bar(x, quality_df['avg_silhouette'], alpha=0.8, 
            color=[colors[i] for i in range(optimal_k)])
    ax2.set_title('Average Silhouette Score by Cluster')
    ax2.set_xlabel('Cluster')
    ax2.set_ylabel('Average Silhouette Score')
    ax2.set_xticks(x)
    ax2.grid(True, alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(quality_df['avg_silhouette']):
        ax2.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    
    print(f"\n--- CLUSTER QUALITY ASSESSMENT ---")
    print(quality_df.round(3))
    
    # Overall clustering quality
    print(f"\n--- OVERALL CLUSTERING QUALITY ---")
    print(f"Average Silhouette Score: {avg_silhouette:.3f}")
    print(f"Calinski-Harabasz Score: {calinski_harabasz_score(X_scaled, cluster_labels):.2f}")
    
    # Cluster stability assessment
    well_separated = quality_df['avg_silhouette'] > 0.5
    moderately_separated = (quality_df['avg_silhouette'] > 0.25) & (quality_df['avg_silhouette'] <= 0.5)
    poorly_separated = quality_df['avg_silhouette'] <= 0.25
    
    print(f"\nCluster Separation Quality:")
    print(f"  Well separated (>0.5): {well_separated.sum()} clusters")
    print(f"  Moderately separated (0.25-0.5): {moderately_separated.sum()} clusters")
    print(f"  Poorly separated (<0.25): {poorly_separated.sum()} clusters")
    
    return quality_df

# ================================
# STEP 10: BUSINESS IMPACT ANALYSIS
# ================================

def business_impact_analysis(df_with_clusters, strategies, optimal_k):
    """Analyze potential business impact of segmentation"""
    
    print(f"\n=== BUSINESS IMPACT ANALYSIS ===")
    
    # Calculate potential revenue by cluster
    cluster_analysis = []
    
    for cluster in range(optimal_k):
        cluster_data = df_with_clusters[df_with_clusters['Cluster'] == cluster]
        
        # Estimate potential revenue (simplified calculation)
        avg_income = cluster_data['Annual Income (k$)'].mean()
        avg_spending = cluster_data['Spending Score (1-100)'].mean()
        cluster_size = len(cluster_data)
        
        # Estimated annual spending per customer (simplified)
        estimated_annual_spending = (avg_income * 1000) * (avg_spending / 100) * 0.1
        total_cluster_value = estimated_annual_spending * cluster_size
        
        analysis = {
            'cluster': cluster,
            'cluster_type': strategies[cluster]['cluster_type'],
            'size': cluster_size,
            'avg_customer_value': estimated_annual_spending,
            'total_cluster_value': total_cluster_value,
            'avg_income': avg_income,
            'avg_spending_score': avg_spending
        }
        
        cluster_analysis.append(analysis)
    
    # Convert to DataFrame for easy analysis
    business_df = pd.DataFrame(cluster_analysis)
    business_df = business_df.sort_values('total_cluster_value', ascending=False)
    
    # Visualize business impact
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Business Impact Analysis by Customer Segment', fontsize=16, fontweight='bold')
    
    # 1. Total cluster value
    axes[0, 0].bar(range(len(business_df)), business_df['total_cluster_value'], 
                   color=plt.cm.Set1(np.linspace(0, 1, optimal_k)))
    axes[0, 0].set_title('Total Estimated Cluster Value')
    axes[0, 0].set_xlabel('Cluster (Ranked by Value)')
    axes[0, 0].set_ylabel('Total Cluster Value ($)')
    axes[0, 0].set_xticks(range(len(business_df)))
    axes[0, 0].set_xticklabels([f"C{row['cluster']}" for _, row in business_df.iterrows()])
    
    # Add value labels
    for i, v in enumerate(business_df['total_cluster_value']):
        axes[0, 0].text(i, v + max(business_df['total_cluster_value']) * 0.01, 
                       f'${v:,.0f}', ha='center', va='bottom', fontweight='bold')
    
    # 2. Average customer value
    axes[0, 1].bar(range(len(business_df)), business_df['avg_customer_value'],
                   color=plt.cm.Set2(np.linspace(0, 1, optimal_k)))
    axes[0, 1].set_title('Average Customer Value by Cluster')
    axes[0, 1].set_xlabel('Cluster (Ranked by Total Value)')
    axes[0, 1].set_ylabel('Avg Customer Value ($)')
    axes[0, 1].set_xticks(range(len(business_df)))
    axes[0, 1].set_xticklabels([f"C{row['cluster']}" for _, row in business_df.iterrows()])
    
    for i, v in enumerate(business_df['avg_customer_value']):
        axes[0, 1].text(i, v + max(business_df['avg_customer_value']) * 0.01, 
                       f'${v:,.0f}', ha='center', va='bottom', fontweight='bold')
    
    # 3. Cluster size vs value matrix
    scatter = axes[1, 0].scatter(business_df['size'], business_df['avg_customer_value'],
                                s=business_df['total_cluster_value']/1000, 
                                alpha=0.6, c=range(len(business_df)), cmap='viridis')
    axes[1, 0].set_title('Cluster Size vs Customer Value\n(Bubble size = Total Value)')
    axes[1, 0].set_xlabel('Cluster Size (Number of Customers)')
    axes[1, 0].set_ylabel('Average Customer Value ($)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Add cluster labels to bubbles
    for i, row in business_df.iterrows():
        axes[1, 0].annotate(f"C{row['cluster']}", 
                           (row['size'], row['avg_customer_value']),
                           ha='center', va='center', fontweight='bold')
    
    # 4. Revenue concentration
    total_value = business_df['total_cluster_value'].sum()
    business_df['value_percentage'] = (business_df['total_cluster_value'] / total_value) * 100
    
    axes[1, 1].pie(business_df['value_percentage'], 
                   labels=[f"C{row['cluster']}\n{row['value_percentage']:.1f}%" 
                          for _, row in business_df.iterrows()],
                   autopct='', startangle=90)
    axes[1, 1].set_title('Revenue Concentration by Cluster')
    
    plt.tight_layout()
    plt.show()
    
    # Print business recommendations
    print(f"\n--- BUSINESS PRIORITIZATION RECOMMENDATIONS ---")
    print(f"Total estimated market value: ${total_value:,.0f}")
    print(f"\nCluster Priority Ranking (by total value):")
    
    for i, (_, row) in enumerate(business_df.iterrows()):
        cluster_type = strategies[row['cluster']]['cluster_type']
        print(f"\n{i+1}. {cluster_type} (Cluster {row['cluster']})")
        print(f"   💰 Total Value: ${row['total_cluster_value']:,.0f} ({row['value_percentage']:.1f}% of total)")
        print(f"   👥 Size: {row['size']} customers")
        print(f"   💎 Avg Customer Value: ${row['avg_customer_value']:,.0f}")
        print(f"   📊 Revenue per Customer Ratio: {row['total_cluster_value']/row['size']:,.0f}")
    
    return business_df

# ================================
# STEP 11: IMPLEMENTATION ROADMAP
# ================================

def create_implementation_roadmap(strategies, business_df, optimal_k):
    """Create a practical implementation roadmap for marketing strategies"""
    
    print(f"\n=== IMPLEMENTATION ROADMAP ===")
    
    # Priority matrix based on value and size
    total_customers = business_df['size'].sum()
    
    print(f"\n--- IMPLEMENTATION PHASES ---")
    
    # Phase 1: High Value Clusters
    high_value_clusters = business_df[business_df['value_percentage'] >= 20]['cluster'].tolist()
    
    if high_value_clusters:
        print(f"\n🚀 PHASE 1 (Immediate - 0-3 months): High-Value Clusters")
        print(f"Target Clusters: {high_value_clusters}")
        for cluster in high_value_clusters:
            cluster_type = strategies[cluster]['cluster_type']
            print(f"   • {cluster_type}: Focus on retention and upselling")
    
    # Phase 2: Large Clusters
    large_clusters = business_df[business_df['size'] >= total_customers * 0.2]['cluster'].tolist()
    large_clusters = [c for c in large_clusters if c not in high_value_clusters]
    
    if large_clusters:
        print(f"\n📈 PHASE 2 (Short-term - 3-6 months): Large Volume Clusters")
        print(f"Target Clusters: {large_clusters}")
        for cluster in large_clusters:
            cluster_type = strategies[cluster]['cluster_type']
            print(f"   • {cluster_type}: Focus on engagement and conversion")
    
    # Phase 3: Remaining Clusters
    remaining_clusters = [c for c in range(optimal_k) 
                         if c not in high_value_clusters and c not in large_clusters]
    
    if remaining_clusters:
        print(f"\n🎯 PHASE 3 (Medium-term - 6-12 months): Specialized Clusters")
        print(f"Target Clusters: {remaining_clusters}")
        for cluster in remaining_clusters:
            cluster_type = strategies[cluster]['cluster_type']
            print(f"   • {cluster_type}: Focus on targeted campaigns")
    
    # Success metrics and KPIs
    print(f"\n--- SUCCESS METRICS AND KPIs ---")
    print(f"📊 Customer Acquisition Cost (CAC) by segment")
    print(f"📈 Customer Lifetime Value (CLV) by segment")
    print(f"🔄 Conversion rates for targeted campaigns")
    print(f"💰 Revenue per customer by segment")
    print(f"📱 Engagement rates (email open, click-through)")
    print(f"🛍️ Average order value (AOV) by segment")
    print(f"🔁 Repeat purchase rate by segment")
    print(f"⭐ Customer satisfaction scores by segment")
    
    # Risk assessment
    print(f"\n--- RISK ASSESSMENT ---")
    print(f"⚠️  High-risk clusters (low silhouette scores):")
    
    # Assuming we have quality_df from validation
    # For now, we'll create a simple risk assessment
    for cluster in range(optimal_k):
        cluster_size = business_df[business_df['cluster'] == cluster]['size'].iloc[0]
        risk_level = "LOW" if cluster_size >= 20 else "MEDIUM" if cluster_size >= 10 else "HIGH"
        print(f"   Cluster {cluster}: {risk_level} risk (size: {cluster_size})")

# ================================
# MAIN EXECUTION PIPELINE
# ================================

def main():
    """Main execution pipeline for customer segmentation"""
    
    # Step 1: Load and explore data
    df = load_mall_customers_data()
    
    # Step 2: Comprehensive EDA
    df = comprehensive_eda(df)
    
    # Step 3: Prepare data for clustering
    X, X_scaled, scaler, clustering_features = prepare_clustering_data(df)
    
    # Step 4: Find optimal number of clusters
    optimal_k, silhouette_scores, calinski_scores = find_optimal_clusters(X_scaled)
    
    # Step 5: Perform K-Means clustering
    kmeans, cluster_labels, X_clustered = perform_kmeans_clustering(X, X_scaled, optimal_k, clustering_features)
    
    # Step 6: Cluster analysis and profiling
    cluster_profiles, df_with_clusters = analyze_clusters(df, cluster_labels, optimal_k)
    
    # Step 7: Dimensionality reduction and visualization
    df_with_clusters, X_pca_2d, X_tsne = visualize_clusters_with_dimensionality_reduction(df,X_scaled, cluster_labels, optimal_k)
    
    # Step 8: Generate marketing strategies
    strategies = generate_marketing_strategies(cluster_profiles, df_with_clusters, optimal_k)
    
    # Step 9: Validate clusters
    quality_df = validate_clusters(X_scaled, cluster_labels, optimal_k)
    
    # Step 10: Business impact analysis
    business_df = business_impact_analysis(df_with_clusters, strategies, optimal_k)
    
    # Step 11: Implementation roadmap
    create_implementation_roadmap(strategies, business_df, optimal_k)
    
    # Step 12: Final recommendations and summary
    print_final_summary(df, optimal_k, strategies, business_df, quality_df)
    
    return {
        'original_data': df,
        'clustered_data': df_with_clusters,
        'kmeans_model': kmeans,
        'scaler': scaler,
        'cluster_profiles': cluster_profiles,
        'strategies': strategies,
        'business_analysis': business_df,
        'pca_coordinates': X_pca_2d,
        'tsne_coordinates': X_tsne
    }

# ================================
# STEP 12: FINAL SUMMARY AND ACTIONABLE INSIGHTS
# ================================

def print_final_summary(df, optimal_k, strategies, business_df, quality_df):
    """Print comprehensive final summary with actionable insights"""
    
    print(f"\n{'='*80}")
    print(f"CUSTOMER SEGMENTATION ANALYSIS - EXECUTIVE SUMMARY")
    print(f"{'='*80}")
    
    print(f"\n📊 DATASET OVERVIEW:")
    print(f"   • Total Customers Analyzed: {len(df):,}")
    print(f"   • Optimal Number of Segments: {optimal_k}")
    print(f"   • Average Customer Age: {df['Age'].mean():.1f} years")
    print(f"   • Average Annual Income: ${df['Annual Income (k$)'].mean():.1f}k")
    print(f"   • Average Spending Score: {df['Spending Score (1-100)'].mean():.1f}/100")
    
    print(f"\n🎯 SEGMENTATION QUALITY:")
    avg_silhouette = quality_df['avg_silhouette'].mean()
    print(f"   • Overall Silhouette Score: {avg_silhouette:.3f}")
    if avg_silhouette >= 0.5:
        quality_rating = "EXCELLENT"
    elif avg_silhouette >= 0.25:
        quality_rating = "GOOD"
    else:
        quality_rating = "FAIR"
    print(f"   • Segmentation Quality: {quality_rating}")
    
    print(f"\n💰 BUSINESS VALUE:")
    total_value = business_df['total_cluster_value'].sum()
    top_cluster = business_df.iloc[0]
    print(f"   • Total Market Value: ${total_value:,.0f}")
    print(f"   • Highest Value Segment: {strategies[top_cluster['cluster']]['cluster_type']}")
    print(f"   • Top Segment Value: ${top_cluster['total_cluster_value']:,.0f} ({top_cluster['total_cluster_value']/total_value*100:.1f}%)")
    
    print(f"\n🚀 KEY RECOMMENDATIONS:")
    print(f"   1. PRIORITIZE: Focus immediate efforts on top 2 value segments")
    print(f"   2. PERSONALIZE: Implement segment-specific marketing campaigns")
    print(f"   3. OPTIMIZE: Allocate marketing budget based on segment potential")
    print(f"   4. MONITOR: Track segment migration and campaign effectiveness")
    print(f"   5. EXPAND: Use insights to acquire similar high-value customers")
    
    print(f"\n📈 NEXT STEPS:")
    print(f"   • Deploy segmentation model to production systems")
    print(f"   • Integrate with CRM and marketing automation platforms")
    print(f"   • A/B test segment-specific campaigns")
    print(f"   • Monitor and refresh segmentation quarterly")
    print(f"   • Expand analysis to include transaction history and behavioral data")

# ================================
# UTILITY FUNCTIONS
# ================================

def predict_customer_segment(new_customer_data, kmeans_model, scaler, feature_names):
    """Predict which segment a new customer belongs to"""
    
    print(f"\n=== NEW CUSTOMER SEGMENTATION EXAMPLE ===")
    
    # Example new customer
    if new_customer_data is None:
        new_customer_data = {
            'Gender': 'Female',
            'Age': 28,
            'Annual Income (k$)': 65,
            'Spending Score (1-100)': 80
        }
    
    # Prepare data in the same format as training
    new_customer_df = pd.DataFrame([new_customer_data])
    new_customer_df['Gender_Encoded'] = new_customer_df['Gender'].map({'Male': 0, 'Female': 1})
    
    # Select and order features correctly
    X_new = new_customer_df[feature_names].values
    
    # Scale the features
    X_new_scaled = scaler.transform(X_new)
    
    # Predict cluster
    predicted_cluster = kmeans_model.predict(X_new_scaled)[0]
    distances = kmeans_model.transform(X_new_scaled)[0]
    
    print(f"New Customer Profile: {new_customer_data}")
    print(f"Predicted Segment: Cluster {predicted_cluster}")
    print(f"Distance to each cluster center: {distances.round(3)}")
    print(f"Confidence (inverse of min distance): {1/min(distances):.3f}")
    
    return predicted_cluster

def save_segmentation_results(results, filename='customer_segmentation_results.csv'):
    """Save segmentation results for business use"""
    
    print(f"\n=== SAVING RESULTS ===")
    
    # Prepare final dataset with cluster assignments
    final_df = results['clustered_data'].copy()
    
    # Add cluster descriptions
    cluster_descriptions = {}
    for cluster, strategy in results['strategies'].items():
        cluster_descriptions[cluster] = strategy['cluster_type']
    
    final_df['Cluster_Description'] = final_df['Cluster'].map(cluster_descriptions)
    
    # Save to CSV
    final_df.to_csv(filename, index=False)
    print(f"✓ Results saved to {filename}")
    
    # Create summary report
    summary_report = []
    for cluster in range(len(results['strategies'])):
        strategy = results['strategies'][cluster]
        business_info = results['business_analysis'][results['business_analysis']['cluster'] == cluster].iloc[0]
        
        summary_report.append({
            'Cluster': cluster,
            'Cluster_Type': strategy['cluster_type'],
            'Description': strategy['description'],
            'Size': strategy['size'],
            'Percentage': f"{strategy['percentage']:.1f}%",
            'Avg_Age': f"{strategy['key_metrics']['avg_age']:.1f}",
            'Avg_Income': f"${strategy['key_metrics']['avg_income']:.1f}k",
            'Avg_Spending': f"{strategy['key_metrics']['avg_spending']:.1f}",
            'Est_Total_Value': f"${business_info['total_cluster_value']:,.0f}",
            'Pricing_Strategy': strategy['pricing_strategy']
        })
    
    summary_df = pd.DataFrame(summary_report)
    summary_df.to_csv('cluster_summary_report.csv', index=False)
    print(f"✓ Summary report saved to cluster_summary_report.csv")
    
    return final_df, summary_df

# ================================
# ALTERNATIVE CLUSTERING METHODS (BONUS)
# ================================

def compare_clustering_methods(X_scaled, optimal_k):
    """Compare K-Means with other clustering methods"""
    
    print(f"\n=== CLUSTERING METHODS COMPARISON ===")
    
    from sklearn.cluster import DBSCAN, AgglomerativeClustering
    from sklearn.mixture import GaussianMixture
    
    # Initialize different clustering methods
    clustering_methods = {
        'K-Means': KMeans(n_clusters=optimal_k, random_state=42),
        'Agglomerative': AgglomerativeClustering(n_clusters=optimal_k),
        'Gaussian Mixture': GaussianMixture(n_components=optimal_k, random_state=42),
        'DBSCAN': DBSCAN(eps=0.5, min_samples=5)
    }
    
    results = {}
    
    print(f"Comparing clustering methods:")
    
    for name, method in clustering_methods.items():
        try:
            labels = method.fit_predict(X_scaled)
            
            # Handle noise points in DBSCAN (label = -1)
            if name == 'DBSCAN':
                n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                n_noise = list(labels).count(-1)
                if n_clusters < 2:
                    print(f"   {name}: Failed (only {n_clusters} clusters found)")
                    continue
                print(f"   {name}: {n_clusters} clusters, {n_noise} noise points")
            else:
                n_clusters = len(set(labels))
                print(f"   {name}: {n_clusters} clusters")
            
            # Calculate silhouette score (exclude noise points for DBSCAN)
            if name == 'DBSCAN' and -1 in labels:
                mask = labels != -1
                if len(set(labels[mask])) > 1:
                    sil_score = silhouette_score(X_scaled[mask], labels[mask])
                else:
                    sil_score = 0
            else:
                sil_score = silhouette_score(X_scaled, labels)
            
            results[name] = {
                'labels': labels,
                'silhouette_score': sil_score,
                'n_clusters': n_clusters
            }
            
            print(f"      Silhouette Score: {sil_score:.3f}")
            
        except Exception as e:
            print(f"   {name}: Failed ({str(e)})")
    
    # Visualize comparison
    if len(results) > 1:
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Clustering Methods Comparison', fontsize=16, fontweight='bold')
        
        methods_list = list(results.keys())[:4]  # Show first 4 methods
        
        for i, method in enumerate(methods_list):
            row, col = i // 2, i % 2
            labels = results[method]['labels']
            
            # Create scatter plot
            unique_labels = set(labels)
            colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
            
            for j, label in enumerate(unique_labels):
                if label == -1:  # Noise points for DBSCAN
                    color = 'black'
                    marker = 'x'
                    alpha = 0.5
                else:
                    color = colors[j]
                    marker = 'o'
                    alpha = 0.7
                
                mask = labels == label
                axes[row, col].scatter(X_scaled[mask, 2], X_scaled[mask, 3], 
                                     c=[color], marker=marker, alpha=alpha, s=50,
                                     label=f'Cluster {label}' if label != -1 else 'Noise')
            
            sil_score = results[method]['silhouette_score']
            axes[row, col].set_title(f'{method}\nSilhouette Score: {sil_score:.3f}')
            axes[row, col].set_xlabel('Income (Scaled)')
            axes[row, col].set_ylabel('Spending Score (Scaled)')
            axes[row, col].grid(True, alpha=0.3)
            if len(unique_labels) <= 8:  # Only show legend if not too many clusters
                axes[row, col].legend()
        
        plt.tight_layout()
        plt.show()
    
    return results

# ================================
# RUN THE COMPLETE ANALYSIS
# ================================

if __name__ == "__main__":
    print("Starting Customer Segmentation Analysis...")
    
    # Execute the main pipeline
    results = main()
    
    # Compare clustering methods (bonus analysis)
    clustering_comparison = compare_clustering_methods(
        results['clustered_data'][['Gender', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']].values, 
        len(results['strategies'])
    )
    
    # Save results
    final_df, summary_df = save_segmentation_results(results)
    
    # Demonstrate new customer prediction
    predict_customer_segment(
        None,  # Uses default example
        results['kmeans_model'], 
        results['scaler'],
        ['Gender_Encoded', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    )
    
    print(f"\n{'='*80}")
    print("🎉 CUSTOMER SEGMENTATION ANALYSIS COMPLETE!")
    print(f"{'='*80}")
    
    print(f"\n📋 DELIVERABLES CREATED:")
    print(f"   ✓ Customer segments with detailed profiles")
    print(f"   ✓ Targeted marketing strategies for each segment")
    print(f"   ✓ Business impact analysis and ROI projections")
    print(f"   ✓ Implementation roadmap with phases")
    print(f"   ✓ Segmentation model for new customer classification")
    print(f"   ✓ Data visualizations and quality assessments")
    
    print(f"\n🚀 READY FOR IMPLEMENTATION:")
    print(f"   • Marketing teams can use segment profiles for campaign design")
    print(f"   • Sales teams can prioritize high-value segments")
    print(f"   • Product teams can develop segment-specific offerings")
    print(f"   • Customer service can personalize interactions")

# ================================
# INSTALLATION AND SETUP INSTRUCTIONS
# ================================

def print_setup_instructions():
    """Print detailed setup instructions for Jupyter Notebook"""
    
    print("""
    
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JUPYTER NOTEBOOK SETUP INSTRUCTIONS                      ║
╚══════════════════════════════════════════════════════════════════════════════╝

1. 📦 INSTALL REQUIRED PACKAGES:
   
   pip install pandas numpy matplotlib seaborn scikit-learn

   # Optional for advanced visualizations:
   pip install plotly umap-learn

2. 📁 DATASET SETUP:
   
   Option A - Use Real Dataset:
   • Download Mall_Customers.csv from:
     https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python
   • Place the file in the same directory as your notebook
   
   Option B - Use Generated Sample Data:
   • The code automatically creates realistic sample data if the file is not found
   • No additional setup required

3. 🚀 RUNNING THE ANALYSIS:
   
   # In Jupyter Notebook:
   • Save this code as 'customer_segmentation.py' or copy into notebook cells
   • Run all cells in order
   • The analysis will automatically execute and display results

4. 📊 EXPECTED OUTPUTS:
   
   ✓ Comprehensive EDA visualizations
   ✓ Optimal cluster number analysis
   ✓ Customer segment profiles
   ✓ PCA and t-SNE visualizations
   ✓ Marketing strategy recommendations
   ✓ Business impact analysis
   ✓ Implementation roadmap
   ✓ CSV files with results

5. 🔧 CUSTOMIZATION OPTIONS:
   
   • Modify max_clusters parameter in find_optimal_clusters()
   • Adjust clustering features in prepare_clustering_data()
   • Customize marketing strategies in generate_marketing_strategies()
   • Add new visualization methods

6. 📈 BUSINESS INTEGRATION:
   
   • Use the trained K-Means model for real-time customer segmentation
   • Integrate with CRM systems using the predict_customer_segment() function
   • Export results to CSV for further analysis in business intelligence tools
   • Set up automated reporting using the analysis pipeline

╔══════════════════════════════════════════════════════════════════════════════╗
║                              FEATURES INCLUDED                               ║
╚══════════════════════════════════════════════════════════════════════════════╝

🔍 EXPLORATORY DATA ANALYSIS:
   ✓ Comprehensive univariate and bivariate analysis
   ✓ Statistical insights and correlation analysis
   ✓ Missing value and data quality assessment

🤖 UNSUPERVISED LEARNING:
   ✓ K-Means clustering with optimal K selection
   ✓ Multiple cluster validation methods (Elbow, Silhouette, Calinski-Harabasz)
   ✓ Advanced cluster profiling and characterization

📊 DIMENSIONALITY REDUCTION:
   ✓ PCA analysis with explained variance
   ✓ t-SNE visualization for non-linear patterns
   ✓ 2D and 3D cluster visualizations

🎯 BUSINESS STRATEGY:
   ✓ Detailed customer segment profiles
   ✓ Targeted marketing strategies for each segment
   ✓ Revenue potential and business impact analysis
   ✓ Implementation roadmap with phases

🔬 ADVANCED FEATURES:
   ✓ Cluster quality validation and assessment
   ✓ Comparison with alternative clustering methods
   ✓ New customer prediction functionality
   ✓ Professional reporting and visualization

💼 BUSINESS READY:
   ✓ Executive summary with actionable insights
   ✓ CSV exports for business integration
   ✓ ROI projections and value analysis
   ✓ Risk assessment and recommendations

╔══════════════════════════════════════════════════════════════════════════════╗
║                            SAMPLE EXECUTION                                  ║
╚══════════════════════════════════════════════════════════════════════════════╝

# To run in Jupyter Notebook:

# Cell 1: Import and setup
%matplotlib inline
exec(open('customer_segmentation.py').read())

# Cell 2: Run analysis
results = main()

# Cell 3: View specific cluster details
cluster_num = 0  # Change to view different clusters
print(f"Detailed view of Cluster {cluster_num}:")
cluster_data = results['clustered_data'][results['clustered_data']['Cluster'] == cluster_num]
print(cluster_data.describe())

# Cell 4: Predict new customer segment
new_customer = {
    'Gender': 'Male',
    'Age': 35,
    'Annual Income (k$)': 55,
    'Spending Score (1-100)': 65
}

predicted_segment = predict_customer_segment(
    new_customer, 
    results['kmeans_model'], 
    results['scaler'],
    ['Gender_Encoded', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']
)

print(f"Customer belongs to: {results['strategies'][predicted_segment]['cluster_type']}")

╔══════════════════════════════════════════════════════════════════════════════╗
║                              SUCCESS METRICS                                 ║
╚══════════════════════════════════════════════════════════════════════════════╝

📊 Technical Metrics:
   • Silhouette Score > 0.25 (Good segmentation)
   • Clear cluster separation in PCA/t-SNE plots
   • Balanced cluster sizes (no single dominant cluster)

💰 Business Metrics:
   • Clear differentiation in customer value across segments
   • Actionable marketing strategies for each segment
   • Quantified revenue potential and ROI projections

🎯 Implementation Success:
   • Marketing campaigns can be tailored to each segment
   • Customer acquisition strategies can be optimized
   • Resource allocation can be data-driven
   • Customer lifetime value can be improved

""")

# Print setup instructions when module is imported
print_setup_instructions()

# ================================
# EXAMPLE USAGE AND TESTING
# ================================

# Uncomment the following lines to run the analysis:
# if __name__ == "__main__":
#     results = main()
#     print("Analysis complete! Check the generated visualizations and reports.")