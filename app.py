"""Interactive terminal version of FitCurve."""
from fitcurve import make_data, fit_model, errors


def main():
    x_train, x_test, y_train, y_test = make_data()
    print("=== FitCurve: try a polynomial degree ===")
    while True:
        text = input("\nDegree 1-10 (q to quit): ").strip()
        if text.lower() == "q":
            break
        try:
            degree = int(text)
            model = fit_model(degree, x_train, y_train)
        except ValueError:
            print("Invalid input. Enter a whole number from 1 to 10.")
            continue

        train, test = errors(model, x_train, x_test, y_train, y_test)
        print(f"Training error: {train:.4f}\nTest error    : {test:.4f}")
        if degree <= 2:
            print("Result: underfitting (model too simple)")
        elif degree >= 8:
            print("Result: slight overfitting on this data")
        else:
            print("Result: good fit")

        x = input("Predict y for x between 0 and 6 (Enter to skip): ").strip()
        if x:
            try:
                value = float(x)
                if not 0 <= value <= 6:
                    raise ValueError
                print(f"Predicted y: {model.predict([[value]])[0]:.4f}")
            except ValueError:
                print("Invalid x. Enter a number from 0 to 6.")


if __name__ == "__main__":
    main()
