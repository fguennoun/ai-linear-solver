Project: linear-solver
======================

Purpose
-------
Teach core concepts of machine learning and generative AI with a minimal Java implementation. The project trains a tiny linear model (one linear neuron) to predict the solution x of equations:
    a * x + b = c
Inputs to the model are (a, b, c). Target is x. The code demonstrates data generation, normalization, train/validation split, gradient computation (backpropagation for a linear neuron), and optimization with Adam.

High-level concepts
-------------------
- AI / Machine Learning: algorithms that learn parameter values from data to map inputs to outputs by minimizing a loss function.
- Generative AI: models that produce new data (text, images, audio). Mechanistically they still rely on parameterized functions trained by gradient-based optimization on large datasets; the main differences are scale, architecture complexity (e.g., transformers), and training/data engineering.
- "Difference is scale": training small models vs. large generative models uses the same core algorithms (gradients, optimizers, normalization, validation), but large models require advanced engineering (distributed training, mixed precision, curriculum, more regularization).

Theoretical background
----------------------
1. Model
   - We use a linear model: y_hat = w0 * a + w1 * b + w2 * c + bias
   - Target y is the true x (where c = a * x + b).
   - Linear model errors arise from parameter mismatch or insufficient input expressivity.

2. Loss
   - Mean Squared Error (MSE): L = (1/N) * sum_i (y_hat_i - y_i)^2
   - For derivations and optimization, we often use per-sample half-MSE: l = 0.5 * (y_hat - y)^2, gradient = (y_hat - y) * d(y_hat)/d(param)

3. Backpropagation (chain rule)
   - For a linear neuron, the gradient is straightforward:
       grad_wj = (y_hat - y) * x_j
       grad_bias = (y_hat - y)
   - Backpropagation generalizes this chain-rule computation through layers.

4. Optimization: Adam
   - Adam maintains two running estimates per parameter:
       m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
       v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
     bias-corrected:
       m_hat = m_t / (1 - beta1^t), v_hat = v_t / (1 - beta2^t)
     parameter update (subtract):
       delta = lr * m_hat / (sqrt(v_hat) + eps)
   - Adam adapts step sizes per-parameter using first/second moments.

5. Normalization
   - Standard scaling: x' = (x - mean) / std
   - Improves numeric stability and convergence speed. Fit statistics should be computed on training set (this demo uses whole dataset for simplicity but notes the proper approach).

6. Train / Validation split
   - Train set: used to adjust parameters.
   - Validation set: used to evaluate generalization and tune hyperparameters.
   - Typical splits: 70/30, 80/20, or cross-validation for small data.

Practical notes
---------------
- Small model here learns to approximate algebraic inversion mapping (a, b, c) -> x. Because the algebraic solution is x = (c - b) / a, a linear model over (a,b,c) can represent that if parameters align properly (with appropriate normalization).
- This project is educational and does not use GPU, advanced frameworks, or large datasets.
- For real-world deep learning, prefer libraries like TensorFlow or PyTorch.

Project structure
-----------------
- pom.xml
- README.md (this file)
- README_fr.md (French version)
- src/main/java/com/example/linear/
  - Main.java
  - NeuralSolver.java
  - AdamOptimizer.java
  - Utils.java

Build & Run
-----------
Requirements: JDK 11+, Maven.

1. Build:
   mvn package

2. Run (from project root):
   mvn exec:java

Implementation details (code overview)
-------------------------------------
- Data generation:
  - Sample x, a, b random -> compute c = a * x + b
  - Assemble inputs (a,b,c) and targets x

- Normalization:
  - Compute mean/std per column and standardize.
  - Note: production practice: compute mean/std on training set only, then apply to val/test.

- Train/validation split:
  - Default 80% train, 20% validation.

- Model:
  - NeuralSolver: parameters array [w0, w1, w2, bias]
  - predict(x): linear combination
  - gradient(x, y): computes gradient of 0.5*(pred - y)^2

- Optimizer:
  - AdamOptimizer: maintains m, v, t and returns update to subtract from parameters

- Training loop:
  - Shuffle training data each epoch
  - Mini-batches average gradients across samples in batch
  - Optimizer computes update; params are updated by params -= update
  - Periodically print train and validation MSE

Formulas & quick derivations
----------------------------
- Per-sample loss (half-MSE): l = 0.5 * (y_hat - y)^2
- d l / d y_hat = (y_hat - y)
- d y_hat / d wj = x_j -> grad_wj = (y_hat - y) * x_j

Hyperparameters used (example)
------------------------------
- Learning rate lr = 0.01
- Adam betas: beta1 = 0.9, beta2 = 0.999, eps = 1e-8
- Epochs = 500
- Batch size = 32
- Train/val split = 80/20

Extensions and experiments
--------------------------
- Compare Adam with plain SGD (implement update = lr * grad).
- Fit normalization stats on train only and apply to val/test.
- Increase dataset size or add noise to targets to evaluate robustness.
- Replace linear model with a small MLP to see non-linear modelling.
- Compare convergence curves between optimizers and learning rates.

FAQ / common pitfalls
---------------------
- Why normalize? Without normalization, features with larger scale dominate gradients and slow down convergence.
- Why bias correction in Adam? To counteract the initialization bias of moment estimates near zero.
- Is the algebraic solution simpler? Yes — this is pedagogical: ML can approximate mathematical inverses but algebraic solution is exact. The example shows training mechanics with an interpretable target.

References
----------
- Kingma & Ba, "Adam: A Method for Stochastic Optimization", 2015.
- Goodfellow, Bengio, Courville, "Deep Learning", MIT Press.
- Practical tutorials on normalization, train/validation/test splits, and optimizer behavior in standard ML texts.
