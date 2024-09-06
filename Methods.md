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

And why is that?

Because the base class, such as ``Aggregative``, ``Non-Aggregative`` or even ``Meta`` are responsible for generating the utilities for the methods that belongs to the base or handling multiclass and binary problems, for easy usage.
Implementing the _fit_method and _predict_method makes solid implementation pattern, since the class of the new method, only needs to care for the method's code.

___


## Base Quantification Methods

Here it is a list of all the methods implemented in mlquantify:

#### Aggregative:

Aggregative methods are methods that aggregate the predictions of a classifier to generate the quantification result.

| Method | Abreviation | Reference | Multiclass |
|---|---|---|---| 
| **Classify & Count** | CC | [Forman](https://link.springer.com/article/10.1007/s10618-008-0097-y) | Yes |
| **Expectation Maximisation Quantifier** | EMQ | [Saerens](https://www.google.com/url?sa=t&rct=j&q=&esrc=s&source=web&cd=&cad=rja&uact=8&ved=2ahUKEwiuroPjuvOHAxVvILkGHR9vJJkQFnoECBYQAQ&url=https%3A%2F%2Fdipot.ulb.ac.be%2Fdspace%2Fbitstream%2F2013%2F68391%2F1%2FDecaestecker_NeuralComp02.pdf&usg=AOvVaw2bRZfg3e8KIPcVbwuSZ2Ty&opi=89978449) | Yes |
| **Friedman Method**| FM | [Friedman](https://jerryfriedman.su.domains/talks/qc.pdf) | Yes |
| **Generalized Adjust Count** | GAC | [Firat](https://arxiv.org/abs/1606.00868) | Yes |
| **Generalized Probabilistic Adjusted Count** | GPAC | [Firat](https://arxiv.org/abs/1606.00868) | Yes |
| **Probabilistic Classify and Count** | PCC | [Bella](https://ieeexplore.ieee.org/abstract/document/5694031) | Yes |
| **Nearest-Neighbor based Quantification** | PWK | [Barranquero](https://www.sciencedirect.com/science/article/pii/S0031320312003391?casa_token=YUdybEKGhhAAAAAA:HMhq6SBW_-c2FvOZtUE4qB0FRWbp_XnxjtkCBfQZU0aKO325EFP48uLLwfLWBzoSY9T6zdP0kSDk) | Yes |
| **Adjusted Classify and Count or Adjusted Count** | ACC | [Forman](https://link.springer.com/article/10.1007/s10618-008-0097-y) | No |
| **Threshold MAX** | MAX | [Forman](https://link.springer.com/chapter/10.1007/11564096_55) | No |
| **Median Sweep** | MS | [Forman](https://link.springer.com/article/10.1007/s10618-008-0097-y) | No |
| **Median Sweep 2** | MS2 | [Forman](https://link.springer.com/article/10.1007/s10618-008-0097-y) | No |
| **Probabilistic Adjusted Classify and Count** | PACC | [Bella](https://ieeexplore.ieee.org/abstract/document/5694031) | No |
| **Threshold 50** | T50 | [Forman](https://link.springer.com/article/10.1007/s10618-008-0097-y) | No |
| **Threshold X** | X | [Forman](https://link.springer.com/article/10.1007/s10618-008-0097-y) | No |
| **Distribution y-Similarity** | DyS | [Maletzke](https://ojs.aaai.org/index.php/AAAI/article/view/4376) | No |
| **Synthetic Distribution y-Similarity** | DySsyn | [Maletzke](https://ieeexplore.ieee.org/abstract/document/9679104) | No |
| **Hellinger Distance Minimization** | HDy | [González-Castro](https://www.sciencedirect.com/science/article/pii/S0020025512004069?casa_token=W6UksOigmp4AAAAA:ap8FK5mtpAzG-s8k2ygfRVgdIBYDGWjEi70ueJ546coP9F-VNaCKE5W_gsAv0bWQiwzt2QoAuLjP) | No |
| **Sample Mean Matching** | SMM | [Hassan](https://ieeexplore.ieee.org/document/9260028) | No |
| **Sample Ordinal Distance** | SORD | [Maletzke](https://ojs.aaai.org/index.php/AAAI/article/view/4376) | No |
|---|---|---|---|


#### Meta:

Meta methods are methods that are not a specift algorithm, but uses several of them to generate the quantification predictions.

| Method | Abreviation | Reference | Multiclass |
|---|---|---|---|
| **Ensemble** | -- | [Pérez-Gállegzo](https://www.sciencedirect.com/science/article/pii/S1566253516300628?casa_token=XblH-3kwhf4AAAAA:oxNRiCdHZQQa1C8BCJM5PBnFrd26p8-9SSBdm8Luf1Dm35w88w0NdpvoCf1RxBBqtshjyAhNpsDd) and [Pérez-Gállegzo](https://www.sciencedirect.com/science/article/pii/S1566253517303652?casa_token=jWmc592j5uMAAAAA:2YNeZGAGD0NJEMkcO-YBr7Ak-Ik7njLEcG8SKdowLdpbJ0mwPjYKKiqvQ-C3qICG8yU0m4xUZ3Yv) | -- |
|---|---|---|---|

#### Non-Aggregative:

Non Aggregative methods are methods that does not rely on classifies predictions.

| Method | Abreviation | Reference | Multiclass |
|---|---|---|---|
| **Hellinger Distance Minimization** | HDx | [González-Castro](https://www.sciencedirect.com/science/article/pii/S0020025512004069?casa_token=W6UksOigmp4AAAAA:ap8FK5mtpAzG-s8k2ygfRVgdIBYDGWjEi70ueJ546coP9F-VNaCKE5W_gsAv0bWQiwzt2QoAuLjP) | Yes |
|---|---|---|---|

___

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

___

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

___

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

___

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
                    selection_metric='ptr',
                    return_type='median',
                    n_jobs=-1,
                    verbose=True)

ensemble.fit(X_train, y_train)

predictions = ensemble.predict(X_test)
```

___


## Saving and Loading Methods

You can save and load methods already fitted by using the ``.save_quantifier()`` on the method instance, and loading them by using the ``mq.utils.load_quantifier()``, see the example below.

```python

import mlquantify as mq
from sklearn.ensemble import RandomForestClassifier

model = mq.methods.FM(RandomForestClassifier())

# You don't need to specify the path to save,
# defaut is 'CLASS_METHOD_NAME.joblib'
model.save_quantifier("")

model_open = mq.utils.load_quantifier("FM.joblib")

```


