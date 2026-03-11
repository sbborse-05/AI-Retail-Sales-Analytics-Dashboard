import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_dataset():

    np.random.seed(42)

    products = ["Laptop","Phone","Tablet","Headphones","Monitor"]
    regions = ["North","South","East","West"]

    rows = []
    start_date = datetime(2024,1,1)

    for i in range(500):

        date = start_date + timedelta(days=np.random.randint(0,365))
        product = np.random.choice(products)
        price = np.random.randint(5000,80000)
        quantity = np.random.randint(1,5)
        region = np.random.choice(regions)

        rows.append([date,product,price,quantity,region])

    df = pd.DataFrame(rows,columns=["date","product","price","quantity","region"])

    # introduce missing values
    df.loc[np.random.choice(df.index,5),"price"] = None

    # introduce duplicates
    df = pd.concat([df,df.iloc[:5]])

    df.to_csv("dataset.csv",index=False)

    print("Dataset generated successfully")

if __name__ == "__main__":
    generate_dataset()