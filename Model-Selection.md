## Grid-Search For Quantification

As a supervised machine learning task, quantification methods rely heavily on selecting the right model hyperparameters. The process of choosing these hyperparameters is commonly referred to as Model Selection, which typically involves testing various configurations and selecting the one that performs best on a held-out validation set, according to a specific evaluation metric, And this process is also called by **Grid-Search**.

If we want a good quantification performance, we can improve the hyperparameters of the classifier, but we cannot evaluate the hyperparameters looking at the classification evaluation, mainly because we want a good aproximation of the class distribution, and in this case, we need to evaluate the models using quantification measurements.
A specift strategy for model selection has been discussed in the paper [Moreo, Alejandro, and Fabrizio Sebastiani. Re-Assessing the "Classify and Count" Quantification Method. ECIR 2021: Advances in Information Retrieval pp 75–91](https://link.springer.com/chapter/10.1007/978-3-030-72240-1_6). A specift strategy for quantification that looks at the quantification-oriented loss.

To use the GridSearch for quantification, you can use the ``GridSearchQ``, and for a given error metric, from ``mq.evaluation.measures``, selects the hyperparameter that minimizes this quantification-oriented loss using a given Protocol (e.g. APP, NPP).
Down below are the code for making grid_search in mlquantify:

___

```python

import mlquantify as mq
from mlquantify.methods import DyS
from mlquantify.model_selection import GridSearchQ
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# Loading dataset from sklearn
features, target = load_breast_cancer(return_X_y=True)

#Splitting into train and test
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.3)


model = DyS(RandomForestClassifier())


# Creating the hyperparameter to iterate over
# the grid search. The specifc Model hyperparameter is the measure of the distance between the distributions of test and train.
# For the model's classifier, the hyperparameter can
# be set with "learner__" before the hyperparameter. 

param_gird = {
    'learner__n_estimators': [100, 500, 1000],
    'learner__criterion': ["gini", "entropy"],
    'measure': ["topsoe", "hellinger"]
}


gs = GridSearchQ(
                model=model,
                param_grid=param_gird,
                protocol='app', # Default
                n_prevs=100,    # Default
                scoring='nae',
                refit=True,     # Default
                val_split=0.3,
                n_jobs=-1,
                verbose=True)

gs.fit(X_train, y_train)

predictions = gs.predict(X_test)

print(predictions)

```

With Output:

```bash
Evaluating combination: 100%|███████████████████████████████████████████████████████████████| 12/12 [00:00<00:00, 61.26it/s]
        Evaluate Combination for (100, 'gini', 'hellinger')
        Evaluate Combination for (100, 'gini', 'topsoe')
        Evaluate Combination for (500, 'gini', 'topsoe')
        Evaluate Combination for (500, 'entropy', 'topsoe')
        Evaluate Combination for (100, 'entropy', 'topsoe')
        Evaluate Combination for (1000, 'gini', 'topsoe')
        Evaluate Combination for (1000, 'gini', 'hellinger')
        Evaluate Combination for (100, 'entropy', 'hellinger')
        Evaluate Combination for (500, 'entropy', 'hellinger')
        Evaluate Combination for (1000, 'entropy', 'topsoe')
        Evaluate Combination for (500, 'gini', 'hellinger')
        Evaluate Combination for (1000, 'entropy', 'hellinger')
        \--ended evaluation of (100, 'gini', 'hellinger')
        \--ended evaluation of (100, 'entropy', 'hellinger')
        \--ended evaluation of (100, 'gini', 'topsoe')
        \--ended evaluation of (100, 'entropy', 'topsoe')
        \--ended evaluation of (500, 'gini', 'hellinger')
        \--ended evaluation of (500, 'gini', 'topsoe')
        \--ended evaluation of (500, 'entropy', 'hellinger')
        \--ended evaluation of (500, 'entropy', 'topsoe')
        \--ended evaluation of (1000, 'gini', 'hellinger')
        \--ended evaluation of (1000, 'gini', 'topsoe')
        \--ended evaluation of (500, 'gini', 'hellinger')
        \--ended evaluation of (500, 'gini', 'topsoe')
        \--ended evaluation of (500, 'entropy', 'hellinger')
        \--ended evaluation of (500, 'entropy', 'topsoe')
        \--ended evaluation of (1000, 'gini', 'hellinger')
        \--ended evaluation of (1000, 'gini', 'topsoe')
        \--ended evaluation of (500, 'gini', 'topsoe')
        \--ended evaluation of (500, 'entropy', 'hellinger')
        \--ended evaluation of (500, 'entropy', 'topsoe')
        \--ended evaluation of (1000, 'gini', 'hellinger')
        \--ended evaluation of (1000, 'gini', 'topsoe')
        \--ended evaluation of (500, 'entropy', 'hellinger')
        \--ended evaluation of (500, 'entropy', 'topsoe')
        \--ended evaluation of (1000, 'gini', 'hellinger')
        \--ended evaluation of (1000, 'gini', 'topsoe')
        \--ended evaluation of (500, 'entropy', 'topsoe')
        \--ended evaluation of (1000, 'gini', 'hellinger')
        \--ended evaluation of (1000, 'gini', 'topsoe')
        \--ended evaluation of (1000, 'gini', 'hellinger')
        \--ended evaluation of (1000, 'gini', 'topsoe')
        \--ended evaluation of (1000, 'gini', 'topsoe')
        \--ended evaluation of (1000, 'entropy', 'hellinger')
        \--ended evaluation of (1000, 'entropy', 'hellinger')
        \--ended evaluation of (1000, 'entropy', 'topsoe')
[GridSearchQ]: Optimization complete. Best score: 0.0060630241297973545, with parameters: {'learner__n_estimators': 500, 'learner__criterion': 'entropy', 'measure': 'topsoe'}.
{0: 0.4182508973311534, 1: 0.5817491026688466}

```

___
