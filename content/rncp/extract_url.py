import json
import re

def extract_lien_description_texts(json_path):
    """Extracts the 'LIEN_URL_DESCRIPTION' texts from a JSON file."""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return [item.get("LIEN_URL_DESCRIPTION", "") for item in data]

def extract_urls_from_text(text):
    """Extracts and prints URLs from a single text block, one per line."""
    url_pattern = re.compile(r'https?:\/\/[^\s\[\]\n]+')
    urls = url_pattern.findall(text)
    for url in urls:
        print(url)

# === Example usage ===
json_file_path = r"content\rncp\rncp.json"
texts = extract_lien_description_texts(json_file_path)

# Treating one text at a time
for i, text in enumerate(texts):
    print(f"\n--- URLs from entry {i+1} ---")
    extract_urls_from_text(text)
