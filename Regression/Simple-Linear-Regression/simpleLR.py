import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
import seaborn as sns
class SimpleLinearRegression:
    def __init__(self,iterations=1000,learning_rate=0.001,threshold=1e-6):
        self.coef_=0
        self.intercept_=0
        self.learning_rate=learning_rate
        self.threshold=threshold
        self.iterations=iterations
        self.is_fitted=False
        self.n_iterations_ = 0
        self.loss_history_=[]

    def fit(self,X,y):
        if isinstance(X,pd.DataFrame):
            if X.shape[1]!=1:
                raise ValueError("SimpleLinearRegression supports exactly one feature.")
            X = X.iloc[:, 0]
        elif isinstance(X,np.ndarray):
            if X.ndim==2:
                if X.shape[1]!=1:
                    raise ValueError("SimpleLinearRegression supports exactly one feature.")
                X = X.flatten()
        
        self.coef_ = 0
        self.intercept_ = 0
        self.is_fitted = False
        self.n_iterations_ = 0
        self.loss_history_ = []

        n=len(X)
        for i in range(self.iterations):
            y_hat = self.coef_*X+self.intercept_
            residual=y-y_hat

            loss=(1/n)*np.sum(residual**2)
            self.loss_history_.append(loss)

            gradient_slope = (-2/n)*np.sum(residual*X)
            gradient_intercept = (-2/n)*(np.sum(residual))

            step_size_slope=self.learning_rate*gradient_slope
            step_size_intercept=self.learning_rate*gradient_intercept
            if abs(step_size_slope) < self.threshold and abs(step_size_intercept) < self.threshold:
                self.n_iterations_ = i + 1
                break

            self.coef_=self.coef_-step_size_slope
            self.intercept_=self.intercept_-step_size_intercept
        
        if self.n_iterations_ == 0:
            self.n_iterations_ = self.iterations

        self.is_fitted=True
        return self
    
    def predict(self,X):
        if not self.is_fitted:
            raise ValueError("Call fit() before predict().")
        if isinstance(X,pd.DataFrame):
            if X.shape[1]!=1:
                raise ValueError("SimpleLinearRegression supports exactly one feature.")
            X = X.iloc[:, 0]
        elif isinstance(X,np.ndarray):
            if X.ndim==2:
                if X.shape[1]!=1:
                    raise ValueError("SimpleLinearRegression supports exactly one feature.")
                X = X.flatten()
        y_predict=self.coef_*X+self.intercept_
        return y_predict
    
    def plot_regression_line(self,X,y):
        y_predict=self.predict(X)
        plt.scatter(X, y, color='blue', label='Data points')
        plt.plot(X, y_predict, color='red', label='Regression line')
        plt.xlabel('X')
        plt.ylabel('y')
        plt.title('Simple Linear Regression')
        plt.legend()
        plt.show()

    def plot_loss(self):
        plt.plot(range(len(self.loss_history_)), self.loss_history_, color='green')
        plt.xlabel('Iterationss')
        plt.ylabel('Cost Function (MSE)')
        plt.title('Cost Function Progress During Gradient Descent')
        plt.show()

    def plot_residuals(self, X, y):
        residuals = y - self.predict(X)
        plt.scatter(X, residuals, color='purple', alpha=0.7)
        plt.axhline(0, color='red', linestyle='--')
        plt.xlabel('X')
        plt.ylabel('Residuals')
        plt.title('Residual Plot')
        plt.show()

    
    def evaluate(self,X,y):
        y_predict=self.predict(X)
        r2=r2_score(y,y_predict)
        mse=mean_squared_error(y,y_predict)
        mae=mean_absolute_error(y,y_predict)
        return {
            "r2_score": r2,
            "mse": mse,
            "mae": mae}
    
    def score(self, X, y):
        y_pred = self.predict(X)
        return r2_score(y, y_pred)
# m=slope
# c=intercept
# learning_rate=learning rate
# gradinet vo hota hai jab apan same function ka derivative do alag alag paramter se le jase idhar ek bar m se aur ek bar c se

    
if __name__=="__main__":
    df=pd.read_csv("File path") 
    print(df.info())
    print(df.describe())

    df=df.drop_duplicates()

    numeric_cols = df.select_dtypes(include=["number"]).columns

    for column in numeric_cols:
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x=column, palette="Set3")
        plt.title(f'Boxplot of {column}', fontsize=14)
        plt.xlabel(column)
        plt.ylabel('Value', fontsize=12)
        plt.grid(True)
        plt.show()

    null_count_num = df[numeric_cols].isnull().sum()
    plt.figure(figsize=(12, 6))
    plt.barh(null_count_num.index, null_count_num.values, color="skyblue")
    plt.title('Number of Null Values per Numeric Column', fontsize=16)
    plt.ylabel('Numeric Columns', fontsize=12)
    plt.xlabel('Number of Null Values', fontsize=12)
    plt.grid(True)
    plt.show()

    df[numeric_cols].hist(bins=30, figsize=(15, 10), color='skyblue', edgecolor='black')
    plt.suptitle('Histograms for Numeric Columns', fontsize=16)
    plt.show()

    corr_matrix=df[numeric_cols].corr()
    plt.figure(figsize=(12,8))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", linewidths=0.5)
    plt.title('Correlation Matrix')
    plt.show()

    corr_with_target = df[numeric_cols].corr()["TARGET(PRICE_IN_LACS)"]
    print(corr_with_target)

    Q1=df[numeric_cols].quantile(0.25)
    Q3=df[numeric_cols].quantile(0.75)
    IQR=Q3-Q1
    lower_bound=Q1- 1.5 * IQR
    upper_bound=Q3+ 1.5 * IQR
    outliers = (df[numeric_cols] < lower_bound) | (df[numeric_cols] > upper_bound)
    print("Number of outliers per column:")
    print(outliers.sum())

    print(df["BHK_OR_RK"].value_counts())

    #-------------------------------pre processing---------------------------
    for col in numeric_cols:
        df[col] = np.clip(df[col], lower_bound[col], upper_bound[col])
    outliers = (df[numeric_cols] < lower_bound) | (df[numeric_cols] > upper_bound)   
    print(outliers.sum())


    scaler=RobustScaler()
    df[numeric_cols]=scaler.fit_transform(df[numeric_cols])

    print(df[numeric_cols].head(50))
    print(df[numeric_cols].describe())  
        
    X=df["SQUARE_FT"]
    y=df["TARGET(PRICE_IN_LACS)"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = SimpleLinearRegression(iterations=10000, learning_rate=0.001)
    model.fit(X_train, y_train)
    model.plot_regression_line(X_train, y_train)
    model.plot_loss()
    model.plot_residuals(X_train, y_train)

    model.plot_regression_line(X_test, y_test)
    model.evaluate(X_test, y_test)

    predictions = model.predict(X_test)
    print("Predicted values for test set:", predictions)


