#pragma once

// Reads a saved cyxwiz_classic_model artifact (written by the classic ML nodes,
// classic_model_common.h) back into the backend model it was fitted as, for the
// Classic Model Predictor node (TOFIX145).

#include "../cox_model.h"

#include <cyxwiz/classic_ml.h>

#include <string>
#include <vector>

namespace cyxwiz {

struct ClassicModelArtifact {
    // NaiveBayesClassifier, KNNClassifier, LogisticRegressionNode, SVMClassifier,
    // SVMRegressor or CoxModel: the node that fitted it.
    std::string model_type;
    std::vector<std::string> feature_names;  // the training feature columns, in order
    std::vector<std::string> class_labels;   // classifiers: class text in class order
    bool numeric_labels = false;             // classifiers: labels were numbers
    std::string target;                      // SVMRegressor: the target column

    // The fitted model; only the one matching model_type is set.
    GaussianNBModel naive_bayes;
    KNNModel knn;
    LogisticModel logistic;
    SVMModel svm;
    // CoxModel (TOFIX269 269.2): the coefficients and the fitted rows' means;
    // a row's risk is (x - mean) . coef, the features left out of the fit
    // (coefficient 0, by index into feature_names) adding nothing.
    std::vector<double> cox_coef;
    std::vector<double> cox_mean;
    std::vector<size_t> cox_left_out;

    // It gives a number per row, not a class: SVMRegressor (a value) or
    // CoxModel (a risk, the log partial hazard).
    bool IsRegressor() const { return model_type == "SVMRegressor" || model_type == "CoxModel"; }
};

// Loads and checks the artifact at `path`; false with `error` set when it is
// not a readable version 1 cyxwiz_classic_model of a known type.
bool LoadClassicModelArtifact(const std::string& path, ClassicModelArtifact& artifact, std::string* error);

}  // namespace cyxwiz
