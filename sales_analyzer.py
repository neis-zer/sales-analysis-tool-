import pandas as pd
import matplotlib.pyplot as plt
import os

# Step 1: Load the CSV file
print("Loading sales data...")
file_path = 'sales_data.csv'
if not os.path.exists(file_path):
    print(f"Error: {file_path} not found. Please make sure the file is in the same directory.")
    exit()

df = pd.read_csv(file_path)
print("Data loaded successfully!")
print(df.head())
print(f"Total records: {len(df)}")

# Step 2: Calculate total sales
df['Total'] = df['Quantity'] * df['Price']
total_sales = df['Total'].sum()
print(f"\nTotal Sales: ${total_sales:,.2f}")

# Step 3: Find best selling product
best_product = df.groupby('Product')['Total'].sum().idxmax()
best_sales = df.groupby('Product')['Total'].sum().max()
print(f"Best Selling Product: {best_product} (${best_sales:,.2f})")

# Step 4: Category-wise sales
category_sales = df.groupby('Category')['Total'].sum()
print("\nCategory-wise Sales:")
for category, sales in category_sales.items():
    print(f"{category}: ${sales:,.2f}")

# Step 5: Monthly sales for plotting
df['Date'] = pd.to_datetime(df['Date'])
df['Month'] = df['Date'].dt.to_period('M')
monthly_sales = df.groupby('Month')['Total'].sum()

# Plot monthly sales
plt.figure(figsize=(10, 6))
monthly_sales.plot(kind='bar')
plt.title('Monthly Sales')
plt.xlabel('Month')
plt.ylabel('Sales ($)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("\nAnalysis complete! Check the graph for monthly sales visualization.")

