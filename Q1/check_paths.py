import os

print("Current Working Directory:", os.getcwd())

print("\nListing train folder:")
print(os.listdir("train"))

print("\nListing train/Cat:")
print(os.listdir("train/Cat"))

print("\nListing train/Dog:")
print(os.listdir("train/Dog"))
