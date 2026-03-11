import matplotlib.pyplot as plt

def plot_results(actual,predicted):

    plt.figure(figsize=(10,5))

    plt.plot(actual.values,label="Actual Sales")
    plt.plot(predicted,label="Predicted Sales")

    plt.title("Actual vs Predicted Sales")
    plt.xlabel("Samples")
    plt.ylabel("Quantity")

    plt.legend()

    plt.show()