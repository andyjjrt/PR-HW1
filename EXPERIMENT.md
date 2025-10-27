### **Experimental Design**

A series of experiments were designed to systematically evaluate the classifiers, based on the suggestions provided in the assignment brief.

1. **Baseline Performance:** An initial experiment was conducted to establish the out-of-the-box performance of each classifier. This involved training and evaluating the SVM, k-NN, and MLP using their default hyperparameter settings in scikit-learn on all five datasets. This provides a baseline against which subsequent improvements can be measured.
2. **Hyperparameter Tuning:** This experiment investigated the impact of key hyperparameters on each classifier's performance. A grid search approach was used to explore a predefined range of values for the most influential parameters:
    - **SVM:** The `C` parameter was varied across `[0.1, 1, 10, 100]` and `gamma` across `['scale', 'auto']`.
    - **k-NN:** The number of neighbors `k` was varied from 1 to 20.
    - **MLP:** The `hidden_layer_sizes` were tested with `(50,)`, `(100,)`, and `(50, 50)`, and the `alpha` regularization parameter was varied across `[0.0001, 0.001, 0.01]`.
3. **Training Sample Size Analysis:** To understand how data availability impacts performance, an experiment was conducted on the Wine dataset. The classifiers were trained on progressively larger subsets of the training data—specifically 25%, 50%, 75%, and 100%—while the validation set remained constant. This helps reveal how quickly each model learns and its susceptibility to underfitting with limited data.