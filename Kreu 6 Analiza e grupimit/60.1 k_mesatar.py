import pandas as pd # importimi i bibliotekave te nevojshme
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

data = pd.read_csv('clustering.csv')  # Ngarkimi i te dhenave

X = data[["LoanAmount","ApplicantIncome"]]
plt.scatter(X["ApplicantIncome"],X["LoanAmount"],c='black')
plt.xlabel('Te ardhurat vjetore')
plt.ylabel('Vlera e huase (Ne mije)')
plt.show()

# Zgjedhja e vezhgimeve te rastit
Qendrat = (X.sample(n=3)) 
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

plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans.labels_, cmap='viridis')

qendrat = kmeans.cluster_centers_     # Shfaqja e qendrave

plt.scatter(qendrat[:, 0], qendrat[:, 1], s=300, c='red', marker='X')
plt.xlabel("Te ardhurat (te shkallezuara)")
plt.ylabel("Vlera e huase (e shkallezuar)")
plt.title("Grupimi K-Means i Aplikanteve te kredise")
plt.show()


import numpy as np
klusterat_unike = np.unique(kmeans.labels_)

# 1. Percaktimi i  markeravee per cdo grup te dhenash
# 'o' = rrethi, 's' = katrori, '^' = trekendeshi, 'D' = diamond
markers = ['o', 's', '^'] 

# Ciklimi ne cdo grup per tu dhene si markerat ashtu dhe ngjyren
for i, k in enumerate(klusterat_unike):
    indekset = (kmeans.labels_ == k)
    
    # Zgjedhja e ngjyrave manualisht ose marrja e tyre nga një hartë e përshtatshme për printim, siç është 'cividis'
    ngjyra = plt.cm.cividis(i / len(klusterat_unike)) 
    
    plt.scatter(
        X_scaled[indekset, 0], 
        X_scaled[indekset, 1], 
        color='white',# ngjyra,
        # edgecolors='black',     # Vijë kufiri e theksuar për qartësi në printim
        # linewidths=0.7,
        label=f'Klusteri {k}',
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
plt.title("Grupimi K-Means i Aplikanteve te kredise", fontsize=14, pad=12)

# Shfaq legjendën qartë në mënyrë që stilet e shënuesve të përputhen në mënyrë të përsosur
plt.legend(fontsize=11, frameon=True, facecolor='white')
plt.show()
