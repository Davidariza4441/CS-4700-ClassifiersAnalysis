import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from prompt_toolkit.utils import to_str
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import datasets
from sklearn.linear_model import Perceptron, LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def data_processing(X, y):
    # Split Data 30/70
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=1, stratify=y)

    # Standardize Data
    sc = StandardScaler()
    # Fit the StandardScaler to the training data to calculate the mean and standard deviation
    sc.fit(X_train)

    # Transform the training data to have a mean of 0 and standard deviation of 1
    X_train_std = sc.transform(X_train)

    # Transform the test data using the same parameters from the training data
    X_test_std = sc.transform(X_test)

    # Training a perceptron model using the standardized training data:
    X_combined_std = np.vstack((X_train_std, X_test_std))
    y_combined = np.hstack((y_train, y_test))

    return y_train, y_test, X_train_std, X_test_std, X_combined_std, y_combined


def train_model(model, X_train_std,y_train,X_test_std,y_test):

    # Fit Perceptron model to the standardized training data (X_train_std) and corresponding labels (y_train)
    model.fit(X_train_std, y_train)

    # Predict the class labels for the standardized test data
    y_pred = model.predict(X_test_std)

    # Calculate the number of misclassified examples
    misclassified_count = (y_test != y_pred).sum()
    return y_pred, misclassified_count

def plot_decision_regions(X, y, classifier, test_idx=None, resolution=0.02):

    # setup marker generator and color map
    markers = ('o', 's', '^', 'v', '<')
    colors = ('red', 'blue', 'lightgreen', 'gray', 'cyan')
    cmap = ListedColormap(colors[:len(np.unique(y))])

    # plot the decision surface
    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx1, xx2 = np.meshgrid(np.arange(x1_min, x1_max, resolution),
                           np.arange(x2_min, x2_max, resolution))
    lab = classifier.predict(np.array([xx1.ravel(), xx2.ravel()]).T)
    lab = lab.reshape(xx1.shape)
    plt.contourf(xx1, xx2, lab, alpha=0.3, cmap=cmap)
    plt.xlim(xx1.min(), xx1.max())
    plt.ylim(xx2.min(), xx2.max())

    # plot class examples
    for idx, cl in enumerate(np.unique(y)):
        plt.scatter(x=X[y == cl, 0],
                    y=X[y == cl, 1],
                    alpha=0.8,
                    c=colors[idx],
                    marker=markers[idx],
                    label=f'Class {cl}',
                    edgecolor='black')

    # highlight test examples
    if test_idx:
        # plot all examples
        X_test, y_test = X[test_idx, :], y[test_idx]

        plt.scatter(X_test[:, 0],
                    X_test[:, 1],
                    c='none',
                    edgecolor='black',
                    alpha=1.0,
                    linewidth=1,
                    marker='o',
                    s=100,
                    label='Test set')

def show_results(X_combined_std, y_combined, model,
                 misclassified_count, X_test_std, y_test, y_pred ):
    cm = confusion_matrix(y_test, y_pred)
    # Output the number of misclassified examples
    print("Model:")
    print(to_str(model))
    print(f'Misclassified examples: {misclassified_count}')
    # Output of Accuracy scores:
    print('Accuracy: %.3f' % accuracy_score(y_test, y_pred))
    print('Accuracy of standard data: %.3f' % model.score(X_test_std, y_test),'\n')

    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    # Subplot 1: Decision Regions
    plt.sca(ax[0])
    plot_decision_regions(X=X_combined_std, y=y_combined,
                          classifier=model, test_idx=range(105, 150))
    ax[0].set_title(f'{to_str(model)} Decision Boundary')

    # Subplot 2: Confusion Matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=['Setosa', 'Versicolor', 'Virginica'])
    disp.plot(ax=ax[1], cmap=plt.cm.Blues)
    ax[1].set_title(f'{to_str(model)} Confusion Matrix')
    plt.tight_layout()

    #Save Plot
    filename = f"{to_str(model).replace(", random_state=1","").replace(' ','_')}_results.png"
    plt.savefig('images/'+filename, dpi=300, bbox_inches='tight')
    print(f"Saved plot successfully as: {filename}")
    plt.show()

def model_analysis(model, y_train, y_test, X_train_std, X_test_std, X_combined_std, y_combined):
    y_pred, misclassified_count = train_model(model,
                                                      X_train_std, y_train, X_test_std, y_test)
    show_results(X_combined_std, y_combined, model,
                 misclassified_count, X_test_std, y_test, y_pred)
def main():
    iris = datasets.load_iris()
    X = iris.data[:, [2, 3]]
    y = iris.target[:]
    y_train, y_test, X_train_std, X_test_std, X_combined_std, y_combined = data_processing(X,y)

    # Instances of the classifiers with fixed random state and with some modifications on hyperparameters
    perceptron = Perceptron(eta0=0.1, random_state=1)
    log_reg = LogisticRegression(C=0.1, random_state=1)
    log_reg_c100 = LogisticRegression(C=100, random_state=1)
    svm = SVC(kernel='linear', C=1.0, random_state=1)
    svm_rbf = SVC(kernel='rbf',gamma='auto', C=1.0, random_state=1)
    svm_rbf_g5 = SVC(kernel='rbf', gamma=5, C=1.0, random_state=1)
    dt = DecisionTreeClassifier(max_depth = 6, random_state=1)
    dt3 = DecisionTreeClassifier(max_depth=3, random_state=1)
    forest = RandomForestClassifier(n_estimators=25,
                                    random_state=1,
                                    n_jobs=2)
    forest100 = RandomForestClassifier(n_estimators=100,
                                    random_state=1,
                                    n_jobs=2)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn50 = KNeighborsClassifier(n_neighbors=50)


    # Model Analysis
    model_analysis(perceptron, y_train, y_test, X_train_std, X_test_std, X_combined_std, y_combined)
    model_analysis(log_reg, y_train, y_test, X_train_std, X_test_std, X_combined_std, y_combined)
    model_analysis(log_reg_c100, y_train, y_test, X_train_std, X_test_std, X_combined_std, y_combined)
    model_analysis(svm, y_train, y_test, X_train_std, X_test_std, X_combined_std, y_combined)
    model_analysis(svm_rbf, y_train, y_test, X_train_std, X_test_std, X_combined_std, y_combined)
    model_analysis(svm_rbf_g5, y_train, y_test, X_train_std, X_test_std, X_combined_std, y_combined)
    model_analysis(dt, y_train, y_test, X_train_std, X_test_std, X_combined_std, y_combined)
    model_analysis(dt3, y_train, y_test, X_train_std, X_test_std, X_combined_std, y_combined)
    model_analysis(forest, y_train, y_test, X_train_std, X_test_std, X_combined_std, y_combined)
    model_analysis(forest100, y_train, y_test, X_train_std, X_test_std, X_combined_std, y_combined)
    model_analysis(knn, y_train, y_test, X_train_std, X_test_std, X_combined_std, y_combined)
    model_analysis(knn50, y_train, y_test, X_train_std, X_test_std, X_combined_std, y_combined)
if __name__ == "__main__":
    main()


