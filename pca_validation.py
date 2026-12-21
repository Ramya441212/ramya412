import pandas as pd 
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
#STEP 1:LOAD THE DATASET
print("DATA VALIDATION AND DIMENSIONALITY REDUCTION")
print("-"*50)
file_path = "input_data.csv"
try:
  df = pd.read_csv(file_path)
  print("\nDataset loaded successfully!")
except FileNotFoundError:
  print("\nError:Dataset file not found!")
  print("Please place input_data.csv in the project folder.")
  raise SystemExit
  #STEP 2:DISPLAY DATASET INFORMATION
  print("\n Original Dataset:")
  print(df.head())
  print("\nDataset Shape:",df.shape)
  print(df.dtypes)
  #STEP 3:DATA VALIDATION
  print("\nDATA VALIDATION")
  print("-"*50)
  if not df.columns.is_unique:
    raise ValueError("Duplicate column names detected!")
    if not all(pd.api.types.is_numeric_dtype(dtype)
               for dtype in df.dtypes):
                 raise TypeError("All columns must contain numerical data!")
                 if df.isnull().values.any():
                   raise ValueError("Missing values detected in the dataset!")
                   if not np.isfinite(df.to_numpy()).all():
                     raise ValueError("Infinite values detected in the dataset!")
                     print("Data validation successfully!")
                     print("All columns contain valid numerical data.")
                     #STEP 4:FFEATURE SCALING 
                     scaler = StandardScaler()
                     scaled_data = scaler.fit_transform(df)
                     print("\nFeature scaling completed!")
                     #STEP 5:APPLY PCA
                     pca = PCA(n_components=0.95)
                     reduced_data = pca.fit_transform(scaled_data)
                     print("\nPCA aplied successfully!")
                     #STEP 6: DISPLAY PCA RESULTS
                     print("\nDIMENSIONALITY REDUCTION RESULTS")
                     print("-"*50)
                     print("Original Number of Features:",df.shape[1])
                     print("Reduced Number of Features:",reduced_data.shape[1])
                     print("\nExplained Variance Ratio:")
                     print(pca.explained_variance_ratio_)
                     print("\nCummulative Explained Variance:")
                     print(np.sum(pca.expalined_variance_ratio_)*100))
                     #STEP 7:CEATE TRANSFORMED DATAFRAME
                     columns=[
                       f"Principl_Component_{i+1}"
                       for i in range(reduced_data.shape[1])
                     ]
                     reduced_df = pd.DataFrame(
                       reduced_data,
                       columns=columns
                     )
                     print("\nTransformed Datset:")
                     print(reduced_df.head())
                     #STEP 8:SAVE THE OUTPUT
                     reduced_df.to_csv("pca_output.csv",index=False)
                     print("\nTransformed dataset saved as pca_output.csv")
                     print("\nPROGRAM EXECUTED SUCCESSFULLY!")
                     
