import pandas as pd

import numpy as np

df=pd.read_csv(r"d:\movie_analyzer\movies_metadata.csv", low_memory=False)

df.head()

ratings=df["vote_average"].values


print(np.isnan(ratings.any()))