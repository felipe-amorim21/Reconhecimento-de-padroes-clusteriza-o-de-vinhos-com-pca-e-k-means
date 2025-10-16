Clusterização de Vinhos com PCA e K-Means
Este é um projeto para a disciplina de Reconhecimento de Padrões, cujo objetivo é agrupar amostras de vinhos com base em suas características químicas, utilizando técnicas de aprendizado não supervisionado.

Objetivos: 
Utilizar a Análise de Componentes Principais (PCA) para reduzir a dimensionalidade do dataset de 13 para 2 dimensões, permitindo a visualização dos dados.

Aplicar o algoritmo de clusterização K-Means nos dados reduzidos para identificar grupos (clusters) de vinhos com características semelhantes.

Comparar os clusters encontrados pelo algoritmo com as classes reais dos vinhos para avaliar a eficácia do modelo.

Célula 1: Importando as Bibliotecas

 ```python 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
```
Esta célula inicial é responsável por importar todas as bibliotecas Python que serão necessárias para a análise.

pandas: Para manipulação de dados em formato de tabela (DataFrame).

matplotlib e seaborn: Para a criação e estilização dos gráficos.

sklearn: A principal biblioteca de Machine Learning, de onde importamos:

load_wine: Para carregar o conjunto de dados de vinhos.

StandardScaler: Para padronizar os dados antes de aplicar o PCA.

PCA: O algoritmo para a Análise de Componentes Principais.

KMeans: O algoritmo de clusterização K-Means.

Célula 2: Carregamento e Preparação dos Dados

 ```Python

# Carrega o dataset de vinhos
wine_data = load_wine()
X = wine_data.data
y_true = wine_data.target

# Padroniza os dados
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Formato original dos dados: {X.shape}")
 ```
Aqui, carregamos e preparamos os dados para a análise.

load_wine(): Carrega o dataset, que contém as 13 características químicas (data) e as classes reais dos vinhos (target).

StandardScaler(): Cria um "padronizador" que transforma os dados para que todas as características tenham média 0 e desvio padrão 1. Isso é crucial para o PCA, pois evita que características com escalas maiores (ex: magnésio) dominem a análise em detrimento das de escalas menores (ex: álcool).

fit_transform(X): Aplica a padronização aos nossos dados.

Célula 3: Redução de Dimensionalidade com PCA
 
 ```Python

# Reduz as 13 dimensões para 2 componentes principais
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Cria um DataFrame com os componentes principais
pca_df = pd.DataFrame(data=X_pca, columns=['Componente Principal 1', 'Componente Principal 2'])

# Verifica a variância explicada
explained_variance = sum(pca.explained_variance_ratio_) * 100
print(f"Variância explicada pelos 2 componentes: {explained_variance:.2f}%")
 ```
O objetivo desta célula é simplificar nossos dados.

PCA(n_components=2): Inicializa o algoritmo PCA, instruindo-o a reduzir as 13 dimensões originais para apenas 2 "Componentes Principais". Esses componentes são novas variáveis que capturam o máximo de informação (variância) possível dos dados originais.

fit_transform(X_scaled): Aplica o PCA aos dados já padronizados.

pd.DataFrame(...): Organiza os dados reduzidos em uma tabela para facilitar a plotagem dos gráficos.

explained_variance_ratio_: Calcula a porcentagem de informação dos dados originais que foi preservada nos 2 novos componentes.

Célula 4: Aplicando o K-Means para Encontrar Clusters

 ```Python

# Aplica o K-Means com 3 clusters
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
y_kmeans = kmeans.fit_predict(X_pca)

# Adiciona os resultados do cluster ao DataFrame
pca_df['Cluster_KMeans'] = y_kmeans
O que esta célula faz? Com os dados agora em 2D, esta célula aplica o K-Means para agrupá-los.

KMeans(n_clusters=3, ...): Inicializa o algoritmo K-Means. Definimos k=3 porque sabemos que o dataset original tem 3 classes de vinhos. Em um problema real, usaríamos métodos como o "Método do Cotovelo" para encontrar o valor ideal de k.

fit_predict(X_pca): Executa o K-Means nos dados reduzidos pelo PCA. O resultado é um array (y_kmeans) onde cada vinho recebe um rótulo de cluster (0, 1 ou 2).

pca_df['Cluster_KMeans'] = y_kmeans: Adiciona esses rótulos como uma nova coluna em nosso DataFrame, para que possamos usá-los nos gráficos.
 ```

Célula 5: Visualização e Comparação dos Resultados

 ```Python

# Configura a figura para ter dois gráficos
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
plt.style.use('seaborn-v0_8-whitegrid')

# Gráfico 1: Clusters encontrados pelo K-Means
sns.scatterplot(x='Componente Principal 1', y='Componente Principal 2', hue='Cluster_KMeans', data=pca_df, palette='viridis', s=100, alpha=0.8, ax=ax1)
ax1.set_title('Clusters Encontrados pelo K-Means após PCA')
centers = kmeans.cluster_centers_
ax1.scatter(centers[:, 0], centers[:, 1], c='red', s=250, alpha=0.7, marker='X', label='Centroides')
ax1.legend()

# Gráfico 2: Classes Reais (gabarito)
pca_df['Classe_Real'] = y_true
sns.scatterplot(x='Componente Principal 1', y='Componente Principal 2', hue='Classe_Real', data=pca_df, palette='viridis', s=100, alpha=0.8, ax=ax2)
ax2.set_title('Classes Reais dos Vinhos (Visualização com PCA)')

plt.suptitle('Combinando PCA e K-Means para Clusterização de Vinhos', fontsize=18)
plt.show()
 ```
Esta célula é responsável por gerar as visualizações que nos permitem interpretar o resultado.

plt.subplots(1, 2, ...): Cria uma "tela" que conterá dois gráficos lado a lado, para facilitar a comparação.

Gráfico da Esquerda (ax1): Plota os vinhos coloridos de acordo com o cluster que o K-Means atribuiu. Os marcadores 'X' em vermelho indicam o centro (centroide) de cada cluster encontrado.

Gráfico da Direita (ax2): Plota os mesmos dados, mas desta vez coloridos de acordo com as classes reais que vieram com o dataset. Este gráfico funciona como nosso "gabarito" para verificar se o agrupamento fez sentido.

plt.show(): Exibe a figura com os dois gráficos.

Resultados e Conclusão
Ao comparar visualmente o gráfico "Clusters Encontrados" com o gráfico "Classes Reais", nota-se uma alta semelhança. Os grupos formados pelo K-Means correspondem quase perfeitamente às classes originais dos vinhos. Isso demonstra que a combinação de PCA para pré-processamento e visualização, seguido pelo K-Means para clusterização, foi uma abordagem eficaz para identificar a estrutura latente nos dados.
