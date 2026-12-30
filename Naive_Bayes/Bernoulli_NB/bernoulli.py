
class NaiveBayesClassifier:
    def __init__(self,alpha=1):
        """
        Initialize the Bernoulli Naive Bayes classifier.

        alpha: Smoothing parameter. Set to 0 for no smoothing.
        """
        self.alpha = alpha
        self.classes_=None
        self.class_prior_ = None
        self.feature_prob_ = None
        self.n_features = None

    # Internal helper functions
    def _compute_class_prior_probab(self,y):
        # Calculates Prior Probablity of each class (P(Class) = Total samples of Class/Total Sample)
        pass
    def _compute_features_probab(self,X,y):
        # Calculate P(feature = 1 | class) for every feature and class.
        # Apply Laplace smoothing if alpha > 0.
        pass
    def _compute_log_likelihood(self,X):
        # Calculate the log-likelihood contribution of each feature for every sample and class.
        pass
    def _join_log_likelihood(self,X):
        # Combine feature log-likelihoods with class log-priors to calculate the final score for each sample and class.
        pass

    # Public API
    def fit(self,X,y):
        # data validation and model training interafce
        pass
    def predict(self,X):
        # calculates class scores and selects the class with the highest score.
        pass
    def predict_probab(self,X):
        # gives out models raw logits or probablities
        pass