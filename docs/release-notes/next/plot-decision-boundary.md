kind: added
area: evaluation
page: user-guide/evaluation/decision-boundary.md

**A Plot node draws a classifier's decision boundary.** Link a Plot node to the Model output of an SVM, KNN, Logistic Regression, Naive Bayes, Decision Tree, Random Forest or Gradient Boosting classifier: the plot runs the fitted model on a grid over two features, shades each cell by the predicted class (or by how sure the model is), draws where the decision changes and puts the test rows of a linked Classic Model Predictor on top with the wrong ones ringed. With three or more features the other features are held at their training median or at a training row's values, and a PCA map of the rows is the other view. Defaults are in Preferences > Studio.
