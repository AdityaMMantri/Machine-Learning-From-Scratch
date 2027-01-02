import numpy as  np

class NaiveBayesClassifier:
    def __init__(self,alpha=1):
        """
        Initialize the Bernoulli Naive Bayes classifier.

        alpha: Smoothing parameter. Set to 0 for no smoothing.
        """
        if alpha<0:
            raise ValueError("alpha must be non-negative")
        self.alpha = alpha
        self.classes_= None
        self.class_prior_ = None
        self.feature_prob_ = None
        self.feature_count_ = None
        self.n_features = None

    # Internal helper functions
    def _compute_class_prior_probab(self,y):
        pass
    def _compute_features_probab(self,X,y):
        pass
    def _compute_log_likelihood(self,X):
        pass
    def _join_log_likelihood(self,X):
        pass

    # Public API
    def fit(self,X,y):
        pass
    def predict(self,X):
        pass
    def predict_probab(self,X):
        pass
 