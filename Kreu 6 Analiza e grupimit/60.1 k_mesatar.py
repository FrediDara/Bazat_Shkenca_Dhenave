import pandas as pd # importimi i bibliotekave te nevojshme
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

data = pd.read_csv('clustering.csv')  # Ngarkimi i te dhenave
plt.figure(figsize=(8,6))
X = data[["LoanAmount","ApplicantIncome"]]
plt.scatter(X["ApplicantIncome"],X["LoanAmount"],c='black')
plt.xlabel('Te ardhurat vjetore')
plt.ylabel('Vlera e huase (Ne mije)')
plt.show()

# Zgjedhja e vezhgimeve te rastit
Qendrat = (X.sample(n=3)) 
plt.figure(figsize=(8,6))
plt.scatter(X["ApplicantIncome"],X["LoanAmount"],c='black')
plt.scatter(Qendrat["ApplicantIncome"], 
           Qendrat["LoanAmount"], s=100, marker='x', c='red')
plt.xlabel('Te ardhurat vjetore')
plt.ylabel('Vlera e huase (Ne mije)')
plt.show()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, init='k-means++',random_state=42)
kmeans.fit(X_scaled)               # Stervitja e KMeans

data['Cluster'] = kmeans.labels_    # Shtimi i etiketave 
plt.figure(figsize=(8,6))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans.labels_, cmap='viridis')

qendrat = kmeans.cluster_centers_     # Shfaqja e qendrave

plt.scatter(qendrat[:, 0], qendrat[:, 1], s=300, c='red', marker='X')
plt.xlabel("Te ardhurat (te shkallezuara)")
plt.ylabel("Vlera e huase (e shkallezuar)")
plt.title("Grupimi k-Mesatar i aplikanteve te kredise")
plt.show()
