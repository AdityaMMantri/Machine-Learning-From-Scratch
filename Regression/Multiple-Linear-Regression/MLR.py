import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder,OneHotEncoder
from sklearn.feature_selection import mutual_info_regression,SelectKBest,f_classif
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
class MultipleLinearRegression:
    def __init__(self,iterations=1000,learning_rate=0.001,threshold=1e-8):
        self.learning_rate=learning_rate
        self.iterations=iterations
        self.coef_=None # works as slope just it is an array of features/attributes
        self.intercept_=0 # it is the B0,intercept
        self.threshold = threshold
        self.loss_history_=[]
        self.n_iterations_ =0
        self.is_fitted=False
    
    def fit(self,X,y):
        if isinstance(X, pd.DataFrame):
            if X.shape[1] < 2:
                raise ValueError(
                "MultipleLinearRegression requires at least two features. "
                "Use SimpleLinearRegression for a single feature.")
            self.feature_names = X.columns.tolist()

        elif isinstance(X, np.ndarray):
            if X.ndim != 2:
                raise ValueError(
                "NumPy input must be a 2-dimensional array.")

            if X.shape[1] < 2:
                raise ValueError(
                "MultipleLinearRegression requires at least two features.")

        else:
            raise TypeError(
            "X must be a pandas DataFrame or a 2-dimensional NumPy array.")
        self.is_fitted = False
        self.n_iterations_ = 0
        self.loss_history_ = []
        self.intercept_ = 0
        self.feature_names = None
        self.n_features_in_ = None
        n_sample,n_feature=X.shape
        self.n_features_in_ = n_feature
        self.coef_=np.zeros(n_feature) #jitne number of columns utne feautres to utna array size chaiye humko
        for i in range(self.iterations):
            y_hat=np.dot(X,self.coef_) + self.intercept_
            residual=y-y_hat

            loss=(1/n_sample)*np.sum(residual**2)
            self.loss_history_.append(loss)

            gradient_coef_=(-2/n_sample)*np.dot(X.T,residual)
            gradient_intercept_=(-2/n_sample)*np.sum(residual)

            step_size_coef_=self.learning_rate*gradient_coef_
            step_size_intercept_=self.learning_rate*gradient_intercept_

            if np.linalg.norm(step_size_coef_) < self.threshold and abs(step_size_intercept_) < self.threshold:
                self.n_iterations_ = i + 1
                break

            self.coef_=self.coef_-step_size_coef_
            self.intercept_=self.intercept_-step_size_intercept_

        if self.n_iterations_ == 0:
            self.n_iterations_ = self.iterations
        self.is_fitted=True
        return self
    
    def predict(self,X):
        if not self.is_fitted:
            raise ValueError("Call fit() before predict().")
        if isinstance(X, pd.DataFrame):
            if X.shape[1] != self.n_features_in_:
                raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}.")

        elif isinstance(X, np.ndarray):
            if X.ndim != 2:
                raise ValueError("NumPy input must be a 2-dimensional array.")

            if X.shape[1] != self.n_features_in_:
                raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}.")

        else:
            raise TypeError("X must be a pandas DataFrame or a 2-dimensional NumPy array.")
        y_pred=np.dot(X,self.coef_)+self.intercept_
        return y_pred
    
    def evaluate(self,X,y):
        y_pred=self.predict(X)
        r2=r2_score(y,y_pred)
        mse=mean_squared_error(y,y_pred)
        mae=mean_absolute_error(y,y_pred)
        return {
            "r2_score": r2,
            "mse": mse,
            "mae": mae}
    
    def score(self, X, y):
        y_pred=self.predict(X)
        return r2_score(y, y_pred)
    
    def plot_loss(self):
        if not self.loss_history_:
            raise ValueError("No loss history found. Call fit() before plot_loss().")

        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(self.loss_history_) + 1),self.loss_history_,color="green")
        plt.xlabel("Iterations")
        plt.ylabel("Loss (MSE)")
        plt.title("Loss Curve During Gradient Descent")
        plt.grid(True)
        plt.show()

    def plot_diagnostics(self,X,y): 
        if self.feature_names is None:
            raise ValueError("plot_diagnostics() requires the model to be fitted using a pandas DataFrame.")   
        X_df=pd.DataFrame(X,columns=self.feature_names)
        X_df["Target"]=y
        sns.pairplot(X_df,diag_kind="hist", hue="Target")
        plt.show()

        n_len=len(self.feature_names)
        n_col=2
        n_rows=(n_len+1)//2

        fig, axes = plt.subplots(nrows=n_rows, ncols=n_col, figsize=(12, n_rows * 6))
        fig.suptitle("Residuals vs. Features", fontsize=16)
        axes = axes.flatten()
        y_pred=self.predict(X)
        residual=y-y_pred

        for i,feature in enumerate(self.feature_names):
            axes[i].scatter(X[feature],residual,color='blue', alpha=0.6)
            axes[i].axhline(y=0, color='red', linestyle='--', lw=2)
            axes[i].set_xlabel(feature)
            axes[i].set_ylabel("Residuals")
            axes[i].grid(True)
        plt.show()

        plt.figure(figsize=(10, 6))
        sns.histplot(residual, kde=True, color='blue', bins=30, stat='density')
        plt.title("Histogram of Residuals", fontsize=16)
        plt.xlabel("Residuals", fontsize=12)
        plt.ylabel("Density", fontsize=12)
        plt.grid(True)
        plt.show()

# Equation-> B0 + B1*x1 + B2*x2.......
# again our aim is to find such values of coef_ and intercept_ such that the sum of the residuals is minimums so that cost function can be minimized
# the cost funciton is the same as SLR just the difference here is we have an array of independent varables
#y_hat=X⋅w+b
if __name__=="__main__":
    df=pd.read_csv(r"F:\Machine-Learning-From-Scratch\Regression\Multiple-Linear-Regression\taxi_trip_pricing.csv")
    print(df)
    #------------------------------------------------EDA--------------------------------------------------
    print(df.info())
    print(df.describe())

    numeric_cols=df.select_dtypes(include=["number"]).columns
    categorical_cols=df.select_dtypes(include=["object"]).columns

    for column in numeric_cols:
        plt.figure(figsize=(10,8))
        sns.boxplot(data=df,x=column)
        plt.title(f'Boxplot of {column}', fontsize=14)
        plt.xlabel(column)
        plt.ylabel('Value', fontsize=12)
        plt.grid(True)
        plt.show()

    sns.pairplot(data=df[numeric_cols],diag_kind="hist")
    plt.show()

    corr_matrix=df[numeric_cols].corr()
    plt.figure(figsize=(12,8))
    sns.heatmap(corr_matrix,annot=True,cmap="coolwarm",linewidths=0.5)
    plt.title('Correlation Matrix')
    plt.show()

    corr_with_target = df[numeric_cols].corr()["Trip_Price"]
    print(corr_with_target)

    for col in categorical_cols:
        plt.figure(figsize=(10, 6))
        sns.countplot(data=df, x=col)
        plt.title(f'Count Plot of {col}', fontsize=14)
        plt.xlabel(col, fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.xticks(rotation=45) 
        plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

    df.hist(bins=30,figsize=(12,8))
    plt.show()

    null_count=df[numeric_cols].isna().sum()
    print(null_count)
    null_count.plot(kind='bar', color='skyblue', edgecolor='black')
    plt.title('Count of Missing Values per Column', fontsize=14)
    plt.xlabel('Columns', fontsize=12)
    plt.ylabel('Count of Missing Values', fontsize=12)
    plt.xticks(rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

    Q1=df[numeric_cols].quantile(0.25)
    Q3=df[numeric_cols].quantile(0.75)
    IQR=Q3-Q1
    lower_bound=Q1- 1.5 * IQR
    upper_bound=Q3+ 1.5 * IQR
    outliers = (df[numeric_cols] < lower_bound) | (df[numeric_cols] > upper_bound)
    print("Number of outliers per column:")
    print(outliers.sum())

    #------------------------------------------------Data Preprocessing-----------------------------------
    df=df.drop_duplicates()

    numeric_imputer=SimpleImputer(strategy="mean")
    df[numeric_cols]=numeric_imputer.fit_transform(df[numeric_cols])

    categeory_imputer=SimpleImputer(strategy="constant",fill_value="Unknown")
    df[categorical_cols]=categeory_imputer.fit_transform(df[categorical_cols])

    encoded_cols=["Traffic_Conditions","Time_of_Day"]
    label_encoder=LabelEncoder()    
    for col in encoded_cols:
        df[col]=label_encoder.fit_transform(df[col])

    print(df[encoded_cols])

    sns.boxplot(data=df, x="Day_of_Week", y="Trip_Price")
    plt.show()

    grp=df.groupby("Day_of_Week")["Trip_Price"].mean()
    print(grp)

    one_hot_encoder = OneHotEncoder(drop="first", sparse_output=False)
    encoded_cols_cat = one_hot_encoder.fit_transform(df[["Weather", "Day_of_Week"]])
    encoded_col_names = one_hot_encoder.get_feature_names_out(["Weather", "Day_of_Week"])
    encoded_df = pd.DataFrame(encoded_cols_cat, columns=encoded_col_names)
    df = pd.concat([df, encoded_df], axis=1)
    df = df.drop(["Weather", "Day_of_Week"], axis=1)
    print(df)
    #----------------------------------------------Feature Selection---------------------------------------
    X=df.drop(["Trip_Price"],axis=1)
    y=df["Trip_Price"]
    mutual_score=mutual_info_regression(X,y)
    mutual_series = pd.Series(mutual_score, index=X.columns)
    mutual_series = mutual_series.sort_values(ascending=False)
    print(mutual_series)

    f_value,p_value=f_classif(X,y)
    top_features = SelectKBest(score_func=f_classif, k=10).fit(X, y)
    selected_features = X.columns[top_features.get_support()]
    print("Selected Features:", selected_features)
    #-------------------------------------------------MLR model-------------------------------------------
    X=df[["Trip_Distance_km","Per_Km_Rate","Trip_Duration_Minutes","Per_Minute_Rate","Traffic_Conditions"]]
    y=df["Trip_Price"]
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
    feature_names = X_train.columns
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()

    X_train = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=feature_names
)

    X_test = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_names
    )
    mlr_model = MultipleLinearRegression(iterations=1500, learning_rate=0.01)
    mlr_model.fit(X_train, y_train)
    mlr_model.predict(X_test)

    # Evaluate the model
    print(mlr_model.evaluate(X_test, y_test))
    mlr_model.plot_loss()
    mlr_model.plot_diagnostics(X_train,y_train)

