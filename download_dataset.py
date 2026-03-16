import os
import zipfile
import gdown

# Google Drive file ID
file_id = '1NMJ0FOxcWH1mwFFeERuY6fgEY-MVgeET'
url = f'https://drive.google.com/uc?id={file_id}'

# Output paths
output_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
os.makedirs(output_dir, exist_ok=True)

output_zip = os.path.join(output_dir, 'dataset.zip')

print(f"Downloading dataset from Google Drive (ID: {file_id})...")
gdown.download(url, output_zip, quiet=False)

print(f"Extracting dataset to {output_dir}...")
with zipfile.ZipFile(output_zip, 'r') as zip_ref:
    zip_ref.extractall(output_dir)

print("Dataset downloaded and extracted successfully.")
