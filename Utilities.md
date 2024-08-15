In the library, we have the package ``mq.utils`` with two types of utilities functions, the ``general purpose`` functions and the ``method purpose`` functions.

- The **general purpose** package have functions that are used all along the library, such as parallel, convert_columns_to_arrays, get_real_prev, and etc
- The **method purpose** package have functions that are used specific to the quantification methods.

### General purpose

##### convert_columns_to_arrays(dataframe, column_names) -> pd.DataFrame
Function for converting the columns with strings but in format of arrays into columns with arrays.

___


##### generate_artificial_indexes(labels, prevalence_list, sample_size, classes) -> list
Function for generating a list of artificial indexes got by the labels but with prevalence ``prevalence_list`` that has a list of prevalences for each class, and used later for APP generating the samples with artificial prevalences.

___


##### get_real_prev(labels) -> dict
Function for getting the real prevalence of a given array of labels, can be a list, numpy array, pandas Series or Dataframe but with 1 column.

___


##### load_quantifier(path) -> Quantifier
Function for loading a quantifier saved with ``model.save_quantifier()``.

___


##### make_prevs(n_dimenstions) -> list
Function for generating artificial prevalences with ``n_dimensions``.

___


##### normalize_prevalence(prevalences, classes) -> dict
Function for normalizing and array of prevalences, the ``prevalences`` parameter can be a dictionary, list or numpy array. in case of dictionary, the classes are not necessary.

___


##### parallel(function, elements, n_jobs, *args) -> Parallel
Function for parallelizing a given function, for each element in ``elements``, and putting the args and the element into the function.

___


##### round_protocol(dataframe, frac) -> pd.DataFrame
Function to round all the values, including the ones that are in array format.

___


### Methods purpose




##### distances functions -> float
Functions that calculate distances between two distributions, the current distances implemented in the library are:
- sqEuclidean
- probsymm
- topsoe
- hellinger

___


##### getHist(scores, nbins) -> np.ndarray
Function to get the histogram of a given array of ``scores``, with ``nbins`` bins.

___


##### get_scores(X_train, Y_train, folds, learner_fitted) -> (np.ndarray, np.ndarray)
Function for getting scores via cross-validation, or if ``learner_fitted`` is True, just return the scores generated with the ``predict_proba`` function.

___


##### MoSS(n, alpha, merge_factor) -> (np.ndarray, np.ndarray)
Function for generating synthetic positive and negative scores, used in the ``DySsyn`` method.

___


##### ternary_search(left, right) -> float
Function to apply a ternary search approach to find the best value that minimize the diference between ``left`` and ``right``, used on ``DyS``.

___


##### adjust_threshold(labels, probabilities, classes) -> (np.ndarray, np.ndarray, np.ndarray)
Function to adjust threshold for the ``Threshold Optimization`` methods, it computes the ``true positive rate (tpr)`` and ``false positive rate (fpr)``.
