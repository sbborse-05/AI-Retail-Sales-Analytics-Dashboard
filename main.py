from dataset_generator import generate_dataset
from data_cleaning import clean_data
from model_training import train_model
from visualization import plot_results

def main():

    print("Step 1: Generating Dataset")
    generate_dataset()

    print("\nStep 2: Cleaning Data")
    df = clean_data("dataset.csv")

    print("\nStep 3: Training ML Model")
    actual,predicted = train_model(df)

    print("\nStep 4: Visualization")
    plot_results(actual,predicted)

if __name__ == "__main__":
    main()