import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from kmedoids import KMedoids

def euclidean(a, b): # Largesa euklidiane
    return np.linalg.norm(a - b)

def manhattan(a, b): # Largesa Manhattan
    return np.sum(np.abs(a - b))

iris = load_iris()   # Ngarkimi i datasetit
X = iris.data

scaler = StandardScaler() 
X_scaled = scaler.fit_transform(X) # Standardizimi

pca = PCA(n_components=2)    # Zvogelimi ne 2D
X_pca = pca.fit_transform(X_scaled)

kmedoids_init = KMedoids(n_clusters=3, init='build', max_iter=0, metric='manhattan',random_state=42) #'k-medoids++' te scikit-learn-extra
kmedoids_init.fit(X_pca)        # Stervitja e modelit kmedoids
initial_medoids = kmedoids_init.cluster_centers_
plt.figure(figsize=(9,6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], color='gray', alpha=0.5)

plt.scatter(initial_medoids[:, 0], initial_medoids[:, 1],
            c='red', marker='X', s=300, label='Initial Medoids')

plt.title("Medoidet fillestare (k-medoids++)")
plt.legend()
plt.show()


klusterat_unike = np.unique(kmedoids_init.labels_)
qendrat = kmedoids_init.cluster_centers_
# 1. Percaktimi i  markeravee per cdo grup te dhenash
# 'o' = rrethi, 's' = katrori, '^' = trekendeshi, 'D' = diamond
markers = ['o', 's', '^'] 

plt.figure(figsize=(9,6))
# Ciklimi ne cdo grup per tu dhene si markerat ashtu dhe ngjyren
for i, k in enumerate(klusterat_unike):
    indekset = (kmedoids_init.labels_ == k)
    
    # Zgjedhja e ngjyrave manualisht ose marrja e tyre nga një hartë e përshtatshme për printim, siç është 'cividis'
    ngjyra = plt.cm.cividis(i / len(klusterat_unike)) 
    
    plt.scatter(
        X_scaled[indekset, 0], 
        X_scaled[indekset, 1], 
        color='white',# ngjyra,
        # edgecolors='black',     # Vijë kufiri e theksuar për qartësi në printim
        # linewidths=0.7,
        label=f'Grupi {k}',
        facecolors='none',     # <--- E bën pjesën e brendshme të markerit plotësisht transparente
        edgecolors='black',      # Vendos ngjyrën e konturit të jashtëm
        marker=markers[i],         # Përdor format e dallueshme
        linewidths=1.1,        # E bën vijëzimin e konturit pak më të trashë/të theksuar
        s=50                   # Madhësi pak më e madhe, në mënyrë që format e zbrazëta të shihen me lehte
)

# 2. Mbajini qendrat e grupimeve të jenë të mëdha dhe shumë të dallueshme (p.sh., një 'X' ose një yll i zbrazët '*')
plt.scatter(
    qendrat[:, 0], 
    qendrat[:, 1], 
    s=250, 
    c='red', 
    marker='X',                 # 'X' i madh dhe i trashë për qendrat
    edgecolors='black', 
    linewidths=1.5,
    label='Qendrat'
)

plt.xlabel("Te ardhurat (te shkallezuara)", fontsize=13)
plt.ylabel("Vlera e huase (e shkallezuar)", fontsize=13)
plt.title("Grupimi k-Medoid i aplikanteve te kredise", fontsize=14, pad=12)

# Shfaq legjendën qartë në mënyrë që stilet e shënuesve të përputhen në mënyrë të përsosur
plt.legend(fontsize=11, frameon=True, facecolor='white')
plt.show()
