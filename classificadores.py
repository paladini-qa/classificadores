import kagglehub
import pandas as pd
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

# Baixar o dataset do Kaggle
path = kagglehub.dataset_download("ajaypalsinghlo/world-happiness-report-2024")

# Encontrar e carregar o arquivo CSV
csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
if csv_files:
    # Carregar o primeiro arquivo CSV encontrado
    file_path = os.path.join(path, csv_files[0])
    df = pd.read_csv(file_path)
    print("Primeiras linhas do dataset:")
    print(df.head())
    print(df.columns.tolist())
    
    # Preparar os dados para classificação
    # Remover colunas não numéricas ou que não são features úteis
    df_clean = df.copy()
    
    # Identificar colunas numéricas (features)
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    
    # Tentar identificar a coluna alvo (happiness score ou similar)
    # Se houver uma coluna de score, vamos categorizá-la
    target_candidates = ['Happiness Score', 'Ladder score', 'Score', 'happiness_score', 'score']
    target_col = None
    for col in target_candidates:
        if col in df_clean.columns:
            target_col = col
            break
    
    # Se não encontrar, usar a primeira coluna numérica como target (categorizada)
    if target_col is None and len(numeric_cols) > 0:
        target_col = numeric_cols[0]
    
    # Remover a coluna alvo das features
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    
    # Remover outras colunas não úteis (como índices)
    cols_to_remove = ['Country', 'Country name', 'Country or region', 'Rank', 'Overall rank']
    for col in cols_to_remove:
        if col in numeric_cols:
            numeric_cols.remove(col)
    
    # Selecionar features
    X = df_clean[numeric_cols].copy()
    
    # Criar variável alvo categorizada
    if target_col and target_col in df_clean.columns:
        y_continuous = df_clean[target_col]
        # Criar categorias baseadas em quartis
        y = pd.qcut(y_continuous, q=3, labels=['Baixo', 'Médio', 'Alto'], duplicates='drop')
    else:
        # Se não houver target, usar a primeira coluna numérica categorizada
        y_continuous = X.iloc[:, 0]
        X = X.iloc[:, 1:]
        y = pd.qcut(y_continuous, q=3, labels=['Baixo', 'Médio', 'Alto'], duplicates='drop')
    
    # Remover linhas com valores NaN
    mask = ~(X.isna().any(axis=1) | y.isna())
    X = X[mask]
    y = y[mask]
    
    # Codificar labels se necessário
    if y.dtype == 'object' or y.dtype.name == 'category':
        le = LabelEncoder()
        y = le.fit_transform(y)
        print(f"\nClasses: {le.classes_}")
    
    print(f"\nShape dos dados: X={X.shape}, y={y.shape}")
    print(f"Features utilizadas: {list(X.columns)}")
    
    # Dividir em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Normalizar features (importante para k-NN e regressão logística)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\n" + "="*80)
    print("APLICAÇÃO DOS CLASSIFICADORES")
    print("="*80)
    
    # 1. DummyClassifier (ZeroR, aleatório ou similar)
    print("\n1. DummyClassifier")
    print("-" * 80)
    
    # ZeroR (most_frequent)
    dummy_most_frequent = DummyClassifier(strategy='most_frequent', random_state=42)
    dummy_most_frequent.fit(X_train, y_train)
    y_pred_dummy_mf = dummy_most_frequent.predict(X_test)
    acc_dummy_mf = accuracy_score(y_test, y_pred_dummy_mf)
    print(f"ZeroR (most_frequent): Acurácia = {acc_dummy_mf:.4f}")
    
    # Aleatório (uniform)
    dummy_uniform = DummyClassifier(strategy='uniform', random_state=42)
    dummy_uniform.fit(X_train, y_train)
    y_pred_dummy_uni = dummy_uniform.predict(X_test)
    acc_dummy_uni = accuracy_score(y_test, y_pred_dummy_uni)
    print(f"\nAleatório (uniform): Acurácia = {acc_dummy_uni:.4f}")
    print(classification_report(y_test, y_pred_dummy_uni))
    
    # Estratificado
    dummy_stratified = DummyClassifier(strategy='stratified', random_state=42)
    dummy_stratified.fit(X_train, y_train)
    y_pred_dummy_strat = dummy_stratified.predict(X_test)
    acc_dummy_strat = accuracy_score(y_test, y_pred_dummy_strat)
    print(f"\nEstratificado: Acurácia = {acc_dummy_strat:.4f}")
    print(classification_report(y_test, y_pred_dummy_strat))
    
    # 2. Regressão Linear Logística
    print("\n2. Regressão Linear Logística")
    print("-" * 80)
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)
    acc_lr = accuracy_score(y_test, y_pred_lr)
    print(f"Acurácia = {acc_lr:.4f}")
    print(classification_report(y_test, y_pred_lr))
    
    # 3. k-NN (variando medida de distância e ponderação)
    print("\n3. k-Nearest Neighbors (k-NN)")
    print("-" * 80)
    
    # k-NN com distância euclidiana e ponderação uniforme
    knn_euclidean_uniform = KNeighborsClassifier(n_neighbors=5, metric='euclidean', weights='uniform')
    knn_euclidean_uniform.fit(X_train_scaled, y_train)
    y_pred_knn_eu_uni = knn_euclidean_uniform.predict(X_test_scaled)
    acc_knn_eu_uni = accuracy_score(y_test, y_pred_knn_eu_uni)
    print(f"Euclidiana + Uniforme (k=5): Acurácia = {acc_knn_eu_uni:.4f}")
    print(classification_report(y_test, y_pred_knn_eu_uni))
    
    # k-NN com distância euclidiana e ponderação por distância
    knn_euclidean_distance = KNeighborsClassifier(n_neighbors=5, metric='euclidean', weights='distance')
    knn_euclidean_distance.fit(X_train_scaled, y_train)
    y_pred_knn_eu_dist = knn_euclidean_distance.predict(X_test_scaled)
    acc_knn_eu_dist = accuracy_score(y_test, y_pred_knn_eu_dist)
    print(f"\nEuclidiana + Distance (k=5): Acurácia = {acc_knn_eu_dist:.4f}")
    print(classification_report(y_test, y_pred_knn_eu_dist))
    
    # k-NN com distância Manhattan e ponderação uniforme
    knn_manhattan_uniform = KNeighborsClassifier(n_neighbors=5, metric='manhattan', weights='uniform')
    knn_manhattan_uniform.fit(X_train_scaled, y_train)
    y_pred_knn_man_uni = knn_manhattan_uniform.predict(X_test_scaled)
    acc_knn_man_uni = accuracy_score(y_test, y_pred_knn_man_uni)
    print(f"\nManhattan + Uniforme (k=5): Acurácia = {acc_knn_man_uni:.4f}")
    print(classification_report(y_test, y_pred_knn_man_uni))
    
    # k-NN com distância Manhattan e ponderação por distância
    knn_manhattan_distance = KNeighborsClassifier(n_neighbors=5, metric='manhattan', weights='distance')
    knn_manhattan_distance.fit(X_train_scaled, y_train)
    y_pred_knn_man_dist = knn_manhattan_distance.predict(X_test_scaled)
    acc_knn_man_dist = accuracy_score(y_test, y_pred_knn_man_dist)
    print(f"\nManhattan + Distance (k=5): Acurácia = {acc_knn_man_dist:.4f}")
    print(classification_report(y_test, y_pred_knn_man_dist))
    
    # k-NN com distância Minkowski (p=3) e ponderação uniforme
    knn_minkowski_uniform = KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=3, weights='uniform')
    knn_minkowski_uniform.fit(X_train_scaled, y_train)
    y_pred_knn_min_uni = knn_minkowski_uniform.predict(X_test_scaled)
    acc_knn_min_uni = accuracy_score(y_test, y_pred_knn_min_uni)
    print(f"\nMinkowski (p=3) + Uniforme (k=5): Acurácia = {acc_knn_min_uni:.4f}")
    print(classification_report(y_test, y_pred_knn_min_uni))
    
    # 4. Árvore de Decisão
    print("\n4. Árvore de Decisão")
    print("-" * 80)
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    y_pred_dt = dt.predict(X_test)
    acc_dt = accuracy_score(y_test, y_pred_dt)
    print(f"Acurácia = {acc_dt:.4f}")
    print(classification_report(y_test, y_pred_dt))
    
    # 5. Naive Bayes
    print("\n5. Naive Bayes (Gaussian)")
    print("-" * 80)
    nb = GaussianNB()
    nb.fit(X_train_scaled, y_train)
    y_pred_nb = nb.predict(X_test_scaled)
    acc_nb = accuracy_score(y_test, y_pred_nb)
    print(f"Acurácia = {acc_nb:.4f}")
    print(classification_report(y_test, y_pred_nb))
    
    # 6. SVM (variando kernel)
    print("\n6. Support Vector Machine (SVM)")
    print("-" * 80)
    
    # SVM com kernel linear
    svm_linear = SVC(kernel='linear', random_state=42)
    svm_linear.fit(X_train_scaled, y_train)
    y_pred_svm_linear = svm_linear.predict(X_test_scaled)
    acc_svm_linear = accuracy_score(y_test, y_pred_svm_linear)
    print(f"Kernel Linear: Acurácia = {acc_svm_linear:.4f}")
    print(classification_report(y_test, y_pred_svm_linear))
    
    # SVM com kernel RBF (Radial Basis Function)
    svm_rbf = SVC(kernel='rbf', random_state=42)
    svm_rbf.fit(X_train_scaled, y_train)
    y_pred_svm_rbf = svm_rbf.predict(X_test_scaled)
    acc_svm_rbf = accuracy_score(y_test, y_pred_svm_rbf)
    print(f"\nKernel RBF: Acurácia = {acc_svm_rbf:.4f}")
    print(classification_report(y_test, y_pred_svm_rbf))
    
    # SVM com kernel polinomial
    svm_poly = SVC(kernel='poly', degree=3, random_state=42)
    svm_poly.fit(X_train_scaled, y_train)
    y_pred_svm_poly = svm_poly.predict(X_test_scaled)
    acc_svm_poly = accuracy_score(y_test, y_pred_svm_poly)
    print(f"\nKernel Polinomial (grau 3): Acurácia = {acc_svm_poly:.4f}")
    print(classification_report(y_test, y_pred_svm_poly))
    
    # SVM com kernel sigmoid
    svm_sigmoid = SVC(kernel='sigmoid', random_state=42)
    svm_sigmoid.fit(X_train_scaled, y_train)
    y_pred_svm_sigmoid = svm_sigmoid.predict(X_test_scaled)
    acc_svm_sigmoid = accuracy_score(y_test, y_pred_svm_sigmoid)
    print(f"\nKernel Sigmoid: Acurácia = {acc_svm_sigmoid:.4f}")
    print(classification_report(y_test, y_pred_svm_sigmoid))
    
    # Comparação de todos os resultados
    print("\n" + "="*80)
    print("COMPARAÇÃO DE TODOS OS CLASSIFICADORES")
    print("="*80)
    
    # Armazenar todos os resultados em uma lista de tuplas
    resultados = [
        ("DummyClassifier (ZeroR)", acc_dummy_mf),
        ("DummyClassifier (Aleatório)", acc_dummy_uni),
        ("DummyClassifier (Estratificado)", acc_dummy_strat),
        ("Regressão Logística", acc_lr),
        ("k-NN (Euclidiana + Uniforme)", acc_knn_eu_uni),
        ("k-NN (Euclidiana + Distance)", acc_knn_eu_dist),
        ("k-NN (Manhattan + Uniforme)", acc_knn_man_uni),
        ("k-NN (Manhattan + Distance)", acc_knn_man_dist),
        ("k-NN (Minkowski + Uniforme)", acc_knn_min_uni),
        ("Árvore de Decisão", acc_dt),
        ("Naive Bayes (Gaussian)", acc_nb),
        ("SVM (Kernel Linear)", acc_svm_linear),
        ("SVM (Kernel RBF)", acc_svm_rbf),
        ("SVM (Kernel Polinomial)", acc_svm_poly),
        ("SVM (Kernel Sigmoid)", acc_svm_sigmoid),
    ]
    
    # Ordenar por acurácia (maior para menor)
    resultados_ordenados = sorted(resultados, key=lambda x: x[1], reverse=True)
    
    # Exibir tabela comparativa
    print(f"\n{'Classificador':<50} {'Acurácia':>10}")
    print("-" * 62)
    for nome, acuracia in resultados_ordenados:
        print(f"{nome:<50} {acuracia:>10.4f}")
    
    # Identificar o melhor classificador
    melhor = resultados_ordenados[0]
    print("\n" + "="*80)
    print(f"🏆 MELHOR CLASSIFICADOR: {melhor[0]}")
    print(f"   Acurácia: {melhor[1]:.4f} ({melhor[1]*100:.2f}%)")
    print("="*80)
    
    # Estatísticas adicionais
    acuracias = [acc for _, acc in resultados]
    print(f"\nEstatísticas das Acurácias:")
    print(f"  Média: {np.mean(acuracias):.4f}")
    print(f"  Desvio Padrão: {np.std(acuracias):.4f}")
    print(f"  Mínima: {np.min(acuracias):.4f}")
    print(f"  Máxima: {np.max(acuracias):.4f}")
    print("="*80)