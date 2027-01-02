import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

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
        self.n_features = None

    # Internal helper functions
    def _compute_class_prior_probab(self,y):
        # Calculates Prior Probablity of each class (P(Class) = Total samples of Class/Total Sample)
        self.class_prior_ = np.array([np.sum(y == Class)/len(y) for Class in self.classes_])

    def _compute_features_probab(self,X,y):
        # Calculate the probability of each feature being 1, given each class.
        # For every unique class:
            # 1. Select all training samples belonging to that class.
            # 2. Count how many times each feature has the value 1.
            # 3. Apply Laplace smoothing using alpha.
            # 4. Divide by the total number of samples in that class, adjusted for smoothing.
            # 5. Store the resulting probabilities in feature_prob_.
        self.feature_prob_ = np.zeros((len(self.classes_), X.shape[1]))

        for i, Class in enumerate(self.classes_):
            X_current_class = X[y==Class]
            self.feature_prob_[i] = (np.sum(X_current_class,axis=0) + self.alpha)/(len(X_current_class) + 2*self.alpha)

        # Storing only X = 1 beacuse P(X=0) = 1-P(X=1)

    def _compute_log_likelihood(self,X):
        # Calculate the log-likelihood contribution of each feature for every sample and class.
        # For every incoming test sample, we:
            # 1. Take all its features.
            # 2. Evaluate each feature against the probabilities learned for a particular class.
            # 3. Calculate the probability of observing those feature values given that class.
            # 4. Take the logarithm and sum the feature-level log probabilities.
            # 5. Repeat for every class.
        log_likelihood = np.zeros((X.shape[0],len(self.classes_)))
        for i in range(len(self.classes_)):
            p = self.feature_prob_[i]
            with np.errstate(divide="ignore"):
                log_probablity = np.where(X==1,np.log(p),np.log1p(-p)) # putting a if else condition because if X=0 and alpha = 0 we would get NAN 
                log_likelihood[:,i] = np.sum(log_probablity, axis=1)
        return log_likelihood
    
    def _join_log_likelihood(self,X):
        # Combine feature log-likelihoods with class log-priors to calculate the final score for each sample and class.
        # For every incoming sample:
            # 1. Calculate its log-likelihood for every class.
            # 2. Calculate the logarithm of each class prior probability.
            # 3. Add the log-prior to the corresponding log-likelihood.
        # This gives us the log joint score:
        # log P(X | Class) + log P(Class).
        scores = self._compute_log_likelihood(X) + np.log(self.class_prior_)
        impossible_samples = np.all(np.isneginf(scores), axis=1)
        # when eveything is -inf does not belong to any class.
        if np.any(impossible_samples):
            raise ValueError(
            "Some samples have zero likelihood under every class. "
            "Try using alpha > 0.")
        return scores

    # Public API
    def fit(self,X,y):
        # data validation and model training interafce
        if X.ndim!=2:
            raise ValueError("X must be a 2D array")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X cannot be empty")

        if y.ndim != 1:
            raise ValueError("y must be a 1D array")
        
        if X.shape[0]!=len(y):
            raise ValueError("X and y must have the same number of samples")

        if not np.all(np.isin(X,[0,1])):
            raise ValueError("Bernoulli Naive Bayes requires binary features")
        
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("At least two classes are required")
        self.n_features = X.shape[1]

        self._compute_class_prior_probab(y)
        self._compute_features_probab(X,y)

        return self

    def predict(self,X):
        # calculates class scores and selects the class with the highest score.
        # Predict the class label for every incoming sample.
            # 1. Validate that X is a 2D array.
            # 2. Check that the number of features matches the training data.
            # 3. Calculate the log joint score for every sample and class.
            # 4. Find the index of the highest-scoring class for each sample.
            # 5. Map the class indices back to their original class labels.
        if self.classes_ is None:
            raise ValueError("Model has not been fitted yet")
        
        if X.ndim!=2:
            raise ValueError("X must be a 2D array")

        if X.shape[1]!=self.n_features:
            raise ValueError("Number of features does not match training data")
        scores = self._join_log_likelihood(X)
        return self.classes_[np.argmax(scores,axis=1)]

    def predict_probab(self,X):
        # gives out models raw logits or probablities
        if self.classes_ is None:
            raise ValueError("Model has not been fitted yet")
        
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        if X.shape[1] != self.n_features:
            raise ValueError("Number of features does not match training data")

        scores = self._join_log_likelihood(X)
        scores = scores - np.max(scores, axis=1, keepdims=True)
        probabilities = np.exp(scores)

        return probabilities/np.sum(probabilities,axis=1,keepdims=True)


# 1. Generating dummy dataset
np.random.seed(42)

n_samples = 1200
n_features = 8

class_probabilities = {
    0: [0.1, 0.2, 0.1, 0.3, 0.2, 0.1, 0.2, 0.1],
    1: [0.5, 0.6, 0.4, 0.5, 0.6, 0.4, 0.5, 0.6],
    2: [0.8, 0.9, 0.7, 0.8, 0.9, 0.8, 0.7, 0.9]}

X, y = [],[]

for Class, probabilities in class_probabilities.items():
    X_class = np.random.binomial(1, probabilities,size=(n_samples // 3, n_features))
    X.append(X_class)
    y.extend([Class] * (n_samples//3))

X = np.vstack(X)
y = np.array(y)

# Shuffle dataset
indices = np.random.permutation(len(y))
X, y = X[indices],y[indices]

# 2. Train-test split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

# 3. custom model
my_model = NaiveBayesClassifier(alpha=1)
my_model.fit(X_train, y_train)

my_predictions = my_model.predict(X_test)
my_probabilities = my_model.predict_probab(X_test)

# 4. Scikit-learn model
sk_model = BernoulliNB(alpha=1, binarize=None)
sk_model.fit(X_train, y_train)

sk_predictions = sk_model.predict(X_test)
sk_probabilities = sk_model.predict_proba(X_test)

print("\n========== ACCURACY ==========")
print("My Model:", accuracy_score(y_test,my_predictions))
print("Sklearn:", accuracy_score(y_test,sk_predictions))

print("\n========== PREDICTION COMPARISON ==========")
print("Identical predictions:", np.array_equal(my_predictions,sk_predictions))

print("\n========== PROBABILITY COMPARISON ==========")
print("Maximum difference:", np.max(np.abs(my_probabilities - sk_probabilities)))
print("All probabilities close:", np.allclose(my_probabilities,sk_probabilities,atol=1e-10))

print("\n========== CUSTOM MODEL ==========")
print(classification_report(y_test,my_predictions))

print("\n========== SKLEARN ==========")
print(classification_report(y_test, sk_predictions))

print("\n========== CONFUSION MATRICES ==========")
print("My Model:\n", confusion_matrix(y_test, my_predictions))
print("Sklearn:\n", confusion_matrix(y_test, sk_predictions))

print("\n========== SAMPLE PREDICTIONS ==========")
for i in range(5):
    print(f"\nActual:{y_test[i]}")
    print(f"My Prediction:{my_predictions[i]}")
    print(f"Sklearn Prediction:{sk_predictions[i]}")
    print(f"My Probabilities:{my_probabilities[i]}")
    print(f"Sklearn Probabilities:{sk_probabilities[i]}")