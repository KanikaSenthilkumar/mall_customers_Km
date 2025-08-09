import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
df=pd.read_excel("Mall_Customers.xlsx")
X = df[['Age','Annual Income (k$)', 'Spending Score (1-100)']]
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

wcss = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=0)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)


plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker='o')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('WCSS')
plt.title('Elbow Method for Optimal k')
plt.show()

kmeans =  KMeans(n_clusters=3,random_state=0)
df['Cluster'] = kmeans.fit_predict(X_scaled)

cluster_summary = df.groupby('Cluster')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean()
print(cluster_summary)

cluster_labels={}
for cluster_id, row in cluster_summary.iterrows():
    if row['Spending Score (1-100)'] > 60 and row['Annual Income (k$)'] > 60:
        cluster_labels[cluster_id] = "Young High Spenders"
    elif row['Spending Score (1-100)'] < 40 and row['Age'] > 40:
        cluster_labels[cluster_id] = "Older Low Spenders"
    elif row['Annual Income (k$)'] > 70 and row['Spending Score (1-100)'] < 40:
        cluster_labels[cluster_id] = "Wealthy Low Spenders"
    else:
        cluster_labels[cluster_id] = "Average Spenders"
df['Cluster_Label'] = df['Cluster'].map(cluster_labels)


cluster_colors = {
    0: 'red',      
    1: 'blue',     
    2: 'green'     
}

plt.figure(figsize=(8, 6))
for cluster_id, label in cluster_labels.items():
    cluster_data = df[df['Cluster'] == cluster_id]
    plt.scatter(
        cluster_data['Annual Income (k$)'], 
        cluster_data['Spending Score (1-100)'], 
        color=cluster_colors[cluster_id],
        label=label,  
        s=50
    )

plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Customer Segments')
plt.legend()
plt.show()

df.to_excel("Customer_Clusters.xlsx", index=False)
print("\nClustered data saved to 'Customer_Clusters.xlsx'")