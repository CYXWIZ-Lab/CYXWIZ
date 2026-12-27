kind: fixed
area: training
page: reference/nodes/categories/analytics.md

**A model step no longer adds a second column of the same name.** The steps that add a class label (Decision Tree, Random Forest, Gradient Boosting with Classes, Naive Bayes, KNN, Logistic Regression, the SVM Classifier and the model predictors) wrote their predictions under a name the table already had, so the table then held two columns of one name and a later step that named it read the first. They now stop before the fit, with the words the steps that add a number already used: *prediction column 'prediction' already exists*. Two model steps in a row need two names: set **Prediction column** in one of them.
