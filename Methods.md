# Methods


Quantification methods can be divided into two main groups: Aggregative and Non-Aggregative. Aggregative methods are methods distinguished by performing quantification through the aggregation of individual classification results. And Non-Aggregative methods are methods that does not depending on classification results for the quantification task.
There is also a third group, the Meta methods, these methods are based on using other quantification methods for generating results.


All the quantification methods on mlquantify are defined as follow:

The base quantification methods must extend the class `quantifier`, and implement the following abstract methods: 

```python

@abstractmethod
def fit(self, X_train, y_train): ...

@abstractmethod
def predict(self, X_test) -> dict: ...
```

But if there is a new method that can be placed into some of the listed groups above, the method must implement the following abstract methods:

```python

# Overwrites the method in the base Quantify class
def multiclass(self) -> bool:
    return True # Default is True (does not need to implement in the case of True)

@abstractmethod
def _fit_method(self, X_train, y_train): ...

@abstractmethod
def _predict_method(self, X_test) -> dict: ...
```

##### And why is that?

Because the base class, such as ``Aggregative``, ``Non-Aggregative`` or even ``Meta`` are responsible for generating the utilities for the methods that belongs to the base or handling multiclass and binary problems, for easy usage.
Implementing the _fit_method and _predict_method makes solid implementation pattern, since the class of the new method, only needs to care for the method's code.

___


Here it is a list of all the methods implemented in mlquantify:

##### Aggregative:

Aggregative methods are methods that aggregate the predictions of a classifier to generate the quantification result.

| Method | Abreviation | Reference | Multiclass |
|---|---|---|---| 
| **Classify & Count** | CC | -- | Yes |
| **Expectation Maximisation Quantifier** | EMQ | -- | Yes |
| **Friedman Method**| FM | -- | Yes |
| **Generalized Probabilistic Adjusted Count** | GPAC | -- | Yes |
| **Probabilistic Classify and Count** | PCC | -- | Yes |
| **Nearest-Neighbor based Quantification** | PWK | -- | Yes |
| **Adjusted Classify and Count or Adjusted Count** | ACC | -- | No |
| **Threshold MAX** | MAX | -- | No |
| **Median Sweep** | MS | -- | No |
| **Median Sweep 2** | MS2 | -- | No |
| **Probabilistic Adjusted Classify and Count** | PACC | -- | No |
| **Threshold 50** | T50 | -- | No |
| **Threshold X** | X | -- | No |
| **Distribution y-Similarity** | DyS | -- | No |
| **Synthetic Distribution y-Similarity** | DySsyn | -- | No |
| **Hellinger Distance Minimization** | HDy | -- | No |
| **Sample Mean Matching** | SMM | -- | No |
| **Sample Ordinal Distance** | SORD | -- | No |
|---|---|---| 


#### Meta:

Meta methods are methods that are not a specift algorithm, but uses several of them to generate the quantification predictions.

| Method | Abreviation | Reference | Multiclass |
|---|---|---|---|
| Ensemble | -- | -- | -- |
|---|---|---|---|

#### Non-Aggregative:

Non Aggregative methods are methods that does not rely on classifies predictions.

| Method | Abreviation | Reference | Multiclass |
|---|---|---|---|
| Hellinger Distance Minimization | HDx | -- | Yes |
|---|---|---|---|


## Basic Usage:

All methods can be imported of many ways, such as:

```python

import mlquantify as mq
from mlquantify.methods import * # Methods here
from mlquantify.methods.aggregative import * # Methods here
from mlquantify.methods.non_aggregative import * # Methods here
from mlquantify.methods.meta import * # Methods here
```

And if you struggle with the name of the methods to import, just look at the abbreviation in the tables above.

For the **aggregative** methods, the usage is:

```python
from mlquantify.methods.aggregative import GAC
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

features, target = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.3)

model = GAC(RandomForestClassifier())
model.fit(X_train, y_train, learner_fitted=False, cv_folds=10)

predictions = model.predict(X_test)
```


For the **non-aggregative** methods, you can implement like this:
```python
from mlquantify.methods.non_aggregative import HDx
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

features, target = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.3)

model = HDx()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
```

And for the **Meta** methods, just do as following:
```python
from mlquantify.methods import FM, Ensemble
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

features, target = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.3)

model = FM(RandomForestClassifier())
ensemble = Ensemble(quantifier=model,
                    size=50,
                    selecion_metric='ptr',
                    return_type='median',
                    n_jobs=-1,
                    verbose=True)

predictions = ensemble.predict(X_test)
```




## References
...


