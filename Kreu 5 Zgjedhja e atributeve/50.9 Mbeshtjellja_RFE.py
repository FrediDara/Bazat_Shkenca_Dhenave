import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression

# 1. Merreni  të dhënat e Boston nga OpenML (as_frame=False kthen vargje NumPy)
boston = fetch_openml(name="boston", version=1, as_frame=True, parser="auto")
x = boston.data
y = boston.target

print("Feature data dimension: ", x.shape)

# 2. Konfigurimi i vlerësuesit dhe përzgjedhësit RFE
selector = RFE(LinearRegression(), n_features_to_select=5, step=1)
selector = selector.fit(x, y)

# 3. Merret maska e filtrit dhe ranku
filter_mask = selector.support_
ranking = selector.ranking_

print("Mask data: ", filter_mask)
print("Ranking: ", ranking)

# 4. Shfaqen të gjitha atributet kundrejt atyre të zgjedhura
Atributet = np.array(boston.feature_names)
print("Te gjitha atributet:")
print(Atributet)

print("Atributet e zgjedhura:")
print(Atributet[filter_mask])



# 3. Krijimi i një DataFrame për të ruajtur rezultatet, në përputhje me formatin e tabelës
results_df = pd.DataFrame({
    'Atributi': boston.feature_names,
    'I zgjedhur': selector.support_,
    'Ranku (RFE)': selector.ranking_
})

# Krijohet indeksi i quajtur 'Columns' që të përputhet me strukturën e kokës (header).
results_df.index.name = 'Columns'

# 4. Shfaqja e tabeles se formatuar
print(results_df.to_string())
