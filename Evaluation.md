
In this library, we implemented two main types of evaluation methods:

- Measures for quantification (e.g., ae, mse, nae, etc.).
- Protocols (e.g., APP, NPP, etc.).


## Measures for Quantification

In terms of machine learning, there is several types of measurements to evaluate a classifier model (e.g., accuracy, re-call, f1-score, etc.), but in terms of quantification, we are not interested in classification measures, but in quantification-oriented loss measures.

The list of measures implemented in this library are described in the following table:

| measure | abbreviation | First proposed |
|---|---|---|
| **Bias**| Bias | -- |
| **Absolute Error** | AE | [Saerens](https://ieeexplore.ieee.org/abstract/document/6789744) |
| **Normalized Absolute Error** | NAE | [Esuli and Sebastiani](https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=f0401ab7579c94dca7fdc5fba6d8f1665d155a58#page=8) |
| **Relative Absolute Error** | RAE | [González-Castro](https://link.springer.com/chapter/10.1007/978-3-642-13022-9_29) |
| **Normalized Relative Absolute Error** | NRAE | [Esuli and Sebastiani](https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=f0401ab7579c94dca7fdc5fba6d8f1665d155a58#page=8) |
| **Squared Error** | SE | [Bella](https://ieeexplore.ieee.org/abstract/document/5694031) |
| **Mean Squared Error** | MSE | -- |
| **Kullback Leibler Divergence** | KLD | [Forman](https://link.springer.com/chapter/10.1007/11564096_55) |
| **Normalized Kullback Leibler Divergence** | NKLD | [Esuli and Sebastiani](https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=f0401ab7579c94dca7fdc5fba6d8f1665d155a58#page=8) |
|---|---|---|


### Basict usage for the measures

All the measures can be found in ``mp.evaluation.measures``, see the usage below:

```python


import mlquantify as mq
from mlquantify.methods.aggregative import PCC
from mlquantify.evaluation.measures import absolute_error, kullback_leibler_divergence

from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


# Fetching the breast cancer dataset from sklearn
features, target = load_breast_cancer(return_X_y=True)

# Splitting into train, test
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.3)

# Creating the model PCC with base Random Forest classifier
model = PCC(RandomForestClassifier())
model.fit(X_train, y_train, learner_fitted=False, cv_folds=10)

pred_prevalence = model.predict(X_test)
real_prevalence = mq.utils.get_real_prev(y_test)

# Computing the errors for the selected measures
error_ae = absolute_error(real_prevalence, pred_prevalence)
error_kld = kullback_leibler_divergence(real_prevalence, pred_prevalence) 


print(f"Error for measure ae  -> {error_ae:.4f}")
print(f"Error for measure kld -> {error_kld}")
```


## Protocols







