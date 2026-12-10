# Prédire la résiliation des clients d'un opérateur télécom

Projet de Machine Learning — Master MECEN, Université de Tours (2026-2027).

- **Auteurs :** ZOSSOUNGBO Angélo  et CODJIA Mario

- **Données :** *Telco Customer Churn* (Kaggle)

## Problématique

> Peut-on prédire, à partir du profil et du contrat d'un client, s'il va résilier son abonnement, afin de cibler des actions de fidélisation ?

Il s'agit d'une **classification binaire supervisée** : la variable cible `Churn` vaut « Yes » si le client est parti le dernier mois, « No » sinon. Le jeu contient 7 043 clients et 21 variables ; **26,5 % des clients sont partis** (classes déséquilibrées).

## Données

- **Source :** [Telco Customer Churn, publié sur Kaggle par BlastChar](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (jeu d'exemple d'IBM). Fichier : `WA_Fn-UseC_-Telco-Customer-Churn.csv`.
- **Licence :** « Fichiers de données © Auteurs originaux ». Le fichier **n'est donc pas redistribué dans ce dépôt**. La méthode de collecte n'est pas documentée sur la page Kaggle.
- **Pour reproduire :** télécharger le fichier sur Kaggle (compte gratuit) et le placer **à la racine du dépôt**, à côté des notebooks. Il est ignoré par Git (`.gitignore`).

## Contenu du dépôt

```
├── README.md
├── Notebook_1_EDA_Telco_Churn.ipynb               # exploration, qualité des données, découpage train/test
├── Notebook_2_Modeles_Telco_Churn.ipynb           # baseline, pipeline, comparaison de 8 modèles
├── Notebook_3_Reglage_Telco_Churn.ipynb           # hyperparamètres, class_weight, choix du modèle
├── Notebook_4_Evaluation_Interpretation_Telco_Churn.ipynb  # test final, interprétation, erreurs
├── figures/                                       # les 14 figures du projet
└── WA_Fn-UseC_-Telco-Customer-Churn.csv           # à télécharger (non versionné)
```

## Installation et exécution

1. Python 3.10 ou plus récent (développé avec Python 3.13).
2. Installer les bibliothèques : `pip install -r requirements.txt`
3. Placer le CSV à la racine (voir « Données »).
4. Exécuter les notebooks **dans l'ordre 1 → 2 → 3 → 4** (*Run All*). Ils sont indépendants (chacun recharge les données) mais refont le même découpage train/test (`random_state=42`).

| Notebook | Durée approximative |
|---|---|
| 1 — Exploration | quelques secondes |
| 2 — Comparaison des modèles | 1 min 30 |
| 3 — Réglage des hyperparamètres | 3 à 5 min |
| 4 — Évaluation et interprétation | environ 10 s |

Les graines aléatoires sont fixées (`random_state=42`) : les résultats sont reproductibles, avec de petits écarts possibles selon les versions de scikit-learn.

## Démarche

1. **Exploration** : qualité (`TotalCharges` stockée en texte, 11 cases vides correspondant à des clients d'ancienneté 0), déséquilibre des classes, variables liées au départ, redondances. Découpage **80 % train / 20 % test, stratifié** : le test n'est utilisé qu'une seule fois, à la fin.


2. **Pipeline** : imputation et normalisation des variables numériques, encodage *one-hot* des variables catégorielles (`ColumnTransformer`), le tout **dans la `Pipeline`** pour éviter toute fuite de données pendant la validation croisée.

3. **Comparaison** par validation croisée stratifiée à 5 plis (train uniquement) de 8 modèles : baseline (classe majoritaire), régression logistique, KNN, SVM, arbre, forêt aléatoire, Gradient Boosting, réseau de neurones. Métriques : F1 (critère principal), rappel, précision, AUC-ROC ; l'accuracy n'est qu'indicative.

4. **Réglage** (`GridSearchCV`, `RandomizedSearchCV`) de la régression logistique, de la forêt et du Gradient Boosting, puis prise en compte du déséquilibre avec `class_weight="balanced"`.

5. **Évaluation finale** du modèle retenu sur le test, **interprétation** (coefficients, importance par permutation) et **analyse des erreurs**.

## Résultats principaux

Modèle final : **régression logistique** (`C = 0,1`, `class_weight="balanced"`).

| Critère | Validation croisée (train) | Test |
|---|---|---|
| F1 | 0,629 | **0,618** |
| Rappel | 0,798 | **0,786** |
| Précision | 0,520 | **0,509** |
| AUC-ROC | 0,846 | **0,841** |
| Accuracy | 0,751 | 0,742 |

- Le modèle détecte **294 des 374 départs** du test, au prix de 284 fausses alertes : environ **1,9 fois plus efficace** qu'un ciblage au hasard.
- Le modèle s'appuie surtout sur l'**ancienneté** et le **type de contrat**. Il a appris le profil « client récent en contrat mensuel » et ne détecte pas les départs de clients installés sous contrat long.
- Le réglage classique des hyperparamètres apporte peu (le F1 plafonne vers 0,60) ; c'est le traitement du déséquilibre (`class_weight`) qui améliore nettement le rappel (de 0,55 à 0,80).
- Baseline (toujours « reste ») : 73,5 % d'accuracy mais un rappel de 0 : l'accuracy seule est trompeuse.

## Limites

- La cible est un instantané (« parti ou resté »), sans date de départ ; la méthode de collecte du jeu de données n'est pas documentée.
- Des clients de profil identique ont parfois un devenir différent : une partie du bruit est irréductible.
- Le test ne compte que 374 départs : les estimations sont incertaines (environ ±0,04 sur le rappel).
- Le compromis rappel/précision dépend de coûts métier inconnus ; seuls 3 modèles sur 8 ont été réglés.
- Les coefficients décrivent des associations, pas des causes.


## Références

- Barsotti, A., Gianini, G., Mio, C., Lin, J., Babbar, H., Singh, A., Taher, F. et Damiani, E. (2024). A Decade of Churn Prediction Techniques in the TelCo Domain: A Survey. *SN Computer Science*, 5, 404. https://doi.org/10.1007/s42979-024-02722-7
- Verbeke, W., Martens, D., Mues, C. et Baesens, B. (2011). Building comprehensible customer churn prediction models with advanced rule induction techniques. *Expert Systems with Applications*, 38(3), 2354-2364. https://doi.org/10.1016/j.eswa.2010.08.023
- He, H. et Garcia, E. A. (2009). Learning from Imbalanced Data. *IEEE Transactions on Knowledge and Data Engineering*, 21(9), 1263-1284. https://doi.org/10.1109/TKDE.2008.239
- Reichheld, F. F. et Sasser, W. E. Jr. (1990). Zero Defections: Quality Comes to Services. *Harvard Business Review*, septembre 1990.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
- BlastChar (s. d.). Telco Customer Churn [jeu de données]. Kaggle, consulté le 16 novembre 2026. https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- IBM Community (2019). Telco Customer Churn. https://community.ibm.com/community/user/businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113

