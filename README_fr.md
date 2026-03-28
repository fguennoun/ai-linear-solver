Projet : linear-solver
======================

But
---
Expliquer les concepts fondamentaux de l'apprentissage automatique et de l'IA générative avec une implémentation Java minimale. Le projet entraîne un modèle linéaire (un seul neurone) pour prédire la solution x de l'équation :
    a * x + b = c
Les entrées sont (a, b, c) et la cible est x. Le code montre la génération de données, la normalisation, la séparation train/validation, le calcul des gradients (backpropagation pour un neurone linéaire) et l'optimisation avec Adam.

Concepts généraux
-----------------
- IA / apprentissage automatique : algorithmes qui apprennent des paramètres à partir de données pour approximer une fonction d'entrée -> sortie en minimisant une fonction de perte.
- IA générative : modèles qui produisent du contenu nouveau (texte, image). Les principes de base restent les mêmes (paramètres appris via gradients), mais la différence principale est l'échelle (architecture, taille des données, infrastructure).
- "La différence est une question d'échelle" : petits modèles et grands modèles génératifs reposent sur les mêmes mécanismes fondamentaux (gradients, optimisateurs, normalisation, validation), mais grands modèles nécessitent des techniques et infrastructures supplémentaires (entraînement distribué, précision mixte, régularisations avancées).

Fondements théoriques
--------------------
1. Modèle
   - Modèle linéaire : y_hat = w0 * a + w1 * b + w2 * c + bias
   - La cible y est le x réel (où c = a * x + b).
   - Un modèle linéaire peut représenter un mapping linéaire des entrées vers la cible si les paramètres le permettent.

2. Perte
   - Mean Squared Error (MSE) : L = (1/N) * sum_i (y_hat_i - y_i)^2
   - Pour la dérivation, on utilise parfois la demi-MSE par échantillon : l = 0.5 * (y_hat - y)^2
     gradient: d l / d param = (y_hat - y) * d(y_hat)/d(param)

3. Backpropagation (règle de la chaîne)
   - Pour le neurone linéaire la dérivée est directe :
       grad_wj = (y_hat - y) * x_j
       grad_bias = (y_hat - y)
   - Backpropagation applique cette règle à travers les couches d'un réseau.

4. Optimiseur : Adam
   - Adam garde deux moments par paramètre :
       m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
       v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
     puis correction de biais et calcul de la mise à jour :
       delta = lr * m_hat / (sqrt(v_hat) + eps)

5. Normalisation
   - Standardisation : x' = (x - mean) / std
   - Rend l'entraînement plus stable et plus rapide. En pratique, calculer mean/std sur le jeu d'entraînement seulement.

6. Split train / validation
   - Train : pour ajuster les paramètres.
   - Validation : pour estimer la généralisation et régler les hyperparamètres.
   - Exemples : 80/20, 70/30, ou validation croisée.

Notes pratiques
---------------
- Ici le modèle apprend à approximer l'inverse algébrique x = (c - b) / a. Mathématiquement la solution existe, l'intérêt est pédagogique pour voir la mécanique d'entraînement.
- Le code est pédagogique : pas d'accélération GPU ni de framework.
- Pour du deep learning réel, utiliser TensorFlow / PyTorch.

Structure du projet
-------------------
- pom.xml
- README.md (anglais)
- README_fr.md (français — ce fichier)
- src/main/java/com/example/linear/
  - Main.java
  - NeuralSolver.java
  - AdamOptimizer.java
  - Utils.java

Compilation & exécution
----------------------
Prérequis : JDK 11+, Maven.

1. Compiler :
   mvn package

2. Exécuter :
   mvn exec:java

(Ajouter le plugin maven-exec dans le pom si nécessaire — déjà inclus.)

Détails d'implémentation (aperçu)
--------------------------------
- Génération de données :
  - On échantillonne x, a, b au hasard et on calcule c = a * x + b.
  - Entrées : (a,b,c), cible : x.

- Normalisation :
  - Moyenne/écart-type par colonne puis standardisation.
  - En pratique : calculer sur le train puis appliquer sur val/test.

- Séparation train/validation :
  - Par défaut 80% train, 20% validation.

- Modèle :
  - NeuralSolver : params [w0, w1, w2, bias]
  - predict(x) : combinaison linéaire
  - gradient(x,y) : gradient de 0.5*(pred - y)^2

- Optimiseur :
  - AdamOptimizer : gère m, v, t et retourne update à soustraire des paramètres

- Boucle d'entraînement :
  - Shuffle des données d'entraînement à chaque epoch
  - Mini-batch : moyenne des gradients sur le batch
  - Adam calcule l'update ; params -= update
  - Impression périodique de la MSE train/val

Formules essentielles
---------------------
- Per-sample loss: l = 0.5 * (y_hat - y)^2
- d l / d y_hat = (y_hat - y)
- d y_hat / d wj = x_j -> grad_wj = (y_hat - y) * x_j

Hyperparamètres (exemple)
-------------------------
- Learning rate lr = 0.01
- beta1 = 0.9, beta2 = 0.999, eps = 1e-8
- Epochs = 500
- Batch size = 32
- Split train/val = 80/20

Expériences suggérées
---------------------
- Comparer Adam et SGD.
- Calculer mean/std sur le train seulement.
- Ajouter bruit aux c (ou y) pour tester robustesse.
- Remplacer le modèle linéaire par un petit MLP.
- Étudier l'effet de LR, batch size et régularisation.

Références
----------
- Diederik P. Kingma, Jimmy Ba — "Adam: A Method for Stochastic Optimization", 2015.
- Ian Goodfellow, Yoshua Bengio, Aaron Courville — "Deep Learning", MIT Press.
