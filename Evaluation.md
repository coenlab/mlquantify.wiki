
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


Evaluating quantification algorithms is thus challenging, due to the fact that the availability of labelled data for testing purposes is not unlimited. There are two main experimental protocols that have been taken in order to deal with this problem; we will here call them the _Natural-Prevalence Protocol (NPP)_ and the _Artificial-Prevalence Protocol (APP)_.

On this library, we implemented just the APP protocol, just because the NPP is just natural colected samples. But in the future we think of implementing this protocol.

___

#### Usage of APP


The basic usage of this protocol is the following:

```python

import mlquantify as mq
from mlquantify.evaluation.protocol import APP
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# Loading dataset from sklearn
features, target = load_breast_cancer(return_X_y=True)

#Splitting into train and test
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.3)

app = APP(models=["CC", "EMQ", "DyS"],
          batch_size=[10, 50, 100],
          learner=RandomForestClassifier(),
          n_prevs=100, # Default
          n_jobs=-1,
          return_type="table",
          measures=["ae", "se"],
          verbose=True)

app.fit(X_train, y_train)

table = app.predict(X_test, y_test)

print(table)
```

And the output would be:
```bash
    QUANTIFIER  REAL_PREVS                                    PRED_PREVS  BATCH_SIZE            ae            se
0           CC  [0.0, 1.0]                                    [0.1, 0.9]          10  9.941860e-02  9.884059e-03
1          EMQ  [0.0, 1.0]   [2.177212591769582e-08, 0.9999999782278741]          10  2.164554e-08  4.685296e-16
2          DyS  [0.0, 1.0]    [0.015920775171128332, 0.9840792248288717]          10  1.582821e-02  2.505323e-04
3           CC  [0.0, 1.0]                                  [0.08, 0.92]          50  7.953488e-02  6.325798e-03
4          EMQ  [0.0, 1.0]   [2.990595811260759e-16, 0.9999999999999997]          50  3.707971e-16  1.428622e-31
..         ...         ...                                           ...         ...           ...           ...
895        EMQ  [1.0, 0.0]      [0.924839131098334, 0.07516086890166596]          50  7.472389e-02  5.583659e-03
896        DyS  [1.0, 0.0]  [0.9999554476059523, 4.4552394047661854e-05]          50  4.429337e-05  1.961902e-09
897         CC  [1.0, 0.0]                                  [0.98, 0.02]         100  1.988372e-02  3.953624e-04
898        EMQ  [1.0, 0.0]     [0.9766599232563423, 0.02334007674365774]         100  2.320438e-02  5.384432e-04
899        DyS  [1.0, 0.0]    [0.9836175593471922, 0.016382440652807813]         100  1.628719e-02  2.652727e-04
```
___

If you want to save the table for later use, you can save and reopen it as follows:

```python
import pandas as pd

# Save the table in csv format
table.to_csv("path_of_table.csv", index=False)

table = pd.read_csv("path_of_table.csv")

print("Data types before conversion ->", type(table["PRED_PREVS"][0]))

# Use the convert_col_to_array to convert
# the coluns with lists, because of when the pandas
# read the table, it converts automatically into strings
table = mq.utils.convert_columns_to_arrays(table)

#round the coluns with lists and all the others
table = mq.utils.round_protocol_df(table, 4)

print("Data types after conversion ->", type(table["PRED_PREVS"][0]))
```

___








