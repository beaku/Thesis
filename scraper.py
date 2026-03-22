import os
import requests
from bs4 import BeautifulSoup
import time

# 1. Define the templates to scrape (Name: Imgflip URL Slug)
MEME_TEMPLATES = {
    "Distracted_Boyfriend": "Distracted-Boyfriend",
    "Epic_Handshake": "Epic-Handshake",
    "Woman_Yelling_At_Cat": "Woman-Yelling-At-Cat",
    "Is_This_A_Pigeon": "Is-This-A-Pigeon",
    "Left_Exit_12": "Left-Exit-12-Off-Ramp"
}

# 2. Configuration
PAGES_TO_SCRAPE_PER_TEMPLATE = 3  # Imgflip usually has 15-20 memes per page
BASE_DIR = "dataset/raw_images"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
}

def create_directories():
    if not os.path.exists(BASE_DIR):
        os.makedirs(BASE_DIR)
    for template in MEME_TEMPLATES.keys():
        path = os.path.join(BASE_DIR, template)
        if not os.path.exists(path):
            os.makedirs(path)

def scrape_imgflip():
    create_directories()
    
    for template_name, slug in MEME_TEMPLATES.items():
        print(f"\n--- Scraping {template_name} ---")
        save_dir = os.path.join(BASE_DIR, template_name)
        download_count = 0
        
        for page in range(1, PAGES_TO_SCRAPE_PER_TEMPLATE + 1):
            url = f"https://imgflip.com/meme/{slug}?page={page}"
            response = requests.get(url, headers=HEADERS)
            
            if response.status_code != 200:
                print(f"Failed to load page {page} for {template_name}")
                continue
                
            soup = BeautifulSoup(response.text, 'html.parser')
            # Imgflip stores meme images with the class 'base-img'
            images = soup.find_all('img', class_='base-img')
            
            for img in images:
                img_url = "https:" + img.get('src')
                # Skip blank templates (they usually have a different URL structure)
                if img_url and not img_url.endswith('blank'):
                    try:
                        img_data = requests.get(img_url, headers=HEADERS).content
                        # Create a unique filename
                        filename = f"{template_name}_{download_count:03d}.jpg"
                        filepath = os.path.join(save_dir, filename)
                        
                        with open(filepath, 'wb') as handler:
                            handler.write(img_data)
                            
                        download_count += 1
                        print(f"Downloaded: {filename}")
                        
                        # Be polite to the server
                        time.sleep(0.5) 
                        
                    except Exception as e:
                        print(f"Error downloading {img_url}: {e}")
            
            time.sleep(2) # Pause between pages
            
        print(f"Finished {template_name}. Total: {download_count} images.")

if __name__ == "__main__":
    scrape_imgflip()