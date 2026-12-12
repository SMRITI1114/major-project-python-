"""Case Study 150: FitCurve - underfitting and overfitting."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

SEED = 42  # fixed seed: same result on every run


def make_data(n=60):
    """Create noisy points around sin(x) and split them 70/30."""
    rng = np.random.default_rng(SEED)
    x = rng.uniform(0, 6, n).reshape(-1, 1)
    y = np.sin(x).ravel() + rng.normal(0, 0.3, n)
    return train_test_split(x, y, test_size=0.3, random_state=SEED)


def check_degree(degree):
    """Reject anything that is not a whole number from 1 to 10."""
    if type(degree) is not int or not 1 <= degree <= 10:
        raise ValueError(f"degree must be a whole number from 1 to 10, got {degree!r}")


def fit_model(degree, x_train, y_train, alpha=None):
    """Plain regression if alpha is None, otherwise Ridge."""
    check_degree(degree)
    model = LinearRegression() if alpha is None else Ridge(alpha=alpha)
    pipe = make_pipeline(PolynomialFeatures(degree, include_bias=False),
                         StandardScaler(), model)
    return pipe.fit(x_train, y_train)


def errors(model, x_train, x_test, y_train, y_test):
    """Return (training MSE, test MSE)."""
    return (mean_squared_error(y_train, model.predict(x_train)),
            mean_squared_error(y_test, model.predict(x_test)))


def main():
    x_train, x_test, y_train, y_test = make_data()

    # Task 1: plot the points
    plt.figure()
    plt.scatter(x_train, y_train, label="Training")
    plt.scatter(x_test, y_test, marker="x", label="Test")
    plt.title("Noisy sine data"); plt.xlabel("x"); plt.ylabel("y"); plt.legend()
    plt.savefig("1_data.png", dpi=150)

    # Task 2: fit degrees 1 to 10
    degrees = list(range(1, 11))
    models, train_err, test_err = {}, [], []
    print("Degree | Train MSE | Test MSE")
    for d in degrees:
        models[d] = fit_model(d, x_train, y_train)
        tr, te = errors(models[d], x_train, x_test, y_train, y_test)
        train_err.append(tr); test_err.append(te)
        print(f"{d:6} | {tr:9.4f} | {te:8.4f}")

    # Task 3: lowest test error
    best = degrees[int(np.argmin(test_err))]
    print(f"\nLowest test error at degree {best}")

    plt.figure()
    plt.plot(degrees, train_err, "o-", label="Training error")
    plt.plot(degrees, test_err, "s--", label="Test error")
    plt.title("Error vs degree"); plt.xlabel("Degree"); plt.ylabel("MSE")
    plt.yscale("log"); plt.legend()
    plt.savefig("2_errors.png", dpi=150)

    grid = np.linspace(x_train.min(), x_train.max(), 300).reshape(-1, 1)
    plt.figure()
    plt.scatter(x_train, y_train, color="grey", label="Training")
    for d, style in [(1, ":"), (4, "-"), (10, "--")]:
        plt.plot(grid, models[d].predict(grid), style, label=f"Degree {d}")
    plt.title("Fitted curves"); plt.xlabel("x"); plt.ylabel("y"); plt.legend()
    plt.savefig("3_curves.png", dpi=150)

    # Task 4: Ridge on degree 10
    print("\nRidge, degree 10\n alpha | Train MSE | Test MSE")
    for a in [0.001, 0.1, 10]:
        tr, te = errors(fit_model(10, x_train, y_train, a),
                        x_train, x_test, y_train, y_test)
        print(f"{a:6} | {tr:9.4f} | {te:8.4f}")

    # Task 5: typical, boundary and invalid inputs
    print("\nInput tests")
    for value in [4, 1, 10, 0, 11, -2, "abc", 2.5]:
        try:
            m = fit_model(value, x_train, y_train)
            print(f"{value!r}: OK, test MSE = {errors(m, x_train, x_test, y_train, y_test)[1]:.4f}")
        except ValueError as e:
            print(f"{value!r}: Error - {e}")


if __name__ == "__main__":
    main()
