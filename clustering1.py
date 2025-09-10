import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples,davies_bouldin_score,calinski_harabasz_score
from sklearn.cluster import AgglomerativeClustering
import scipy.cluster.hierarchy as sni
import warnings
warnings.filterwarnings('ignore')

import joblib 

#loading data set---------------

df = pd.read_csv(r"C:\Users\indur\Downloads\mall_customers_sample.csv")
print(df)

#EDA

print(df.shape)
print(df.info())
print(df.describe())
print(df.isnull())
print(df.head())
print(df.tail())

#converting data in numerics 

df['Age'] = pd.to_numeric(df['Age'])
df['Annual Income (k$)'] = pd.to_numeric(df['Annual Income (k$)'])
df['Spending Score (1-100)'] = pd.to_numeric(df['Spending Score (1-100)'])

#feture values

x = df[['Age','Annual Income (k$)','Spending Score (1-100)']]

#scaling

scale = StandardScaler()
x_train = scale.fit_transform(x)

#model 

model = KMeans(n_clusters=3)
model.fit(x_train)
y_pred = model.predict(x_train)
print(y_pred)
df['cluster'] = y_pred
print(df)

#mertics # internal

print('silhouette_score:',silhouette_samples(x_train,y_pred))
print('davies_bouldin_score:',davies_bouldin_score(x_train,y_pred))
print('calinski_harabaze_score:',calinski_harabasz_score(x_train,y_pred))

#calculation

result = df.head(5)
print(result)

sort_order = df.sort_values(by='cluster')
print(sort_order)

#visulization


plt.scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'], 
            c=df['cluster'], cmap='viridis', s=50, marker='X', label='Centroids')
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segmentation with KMeans")
plt.show()

joblib.dump(model, "kmeans_model.pkl")


