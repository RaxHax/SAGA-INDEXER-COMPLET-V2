"""
Web Scraper for Reykjavik Museum of Photography

This module provides a GUI-based web scraper for downloading images and descriptions
from the Reykjavik Museum of Photography website (borgarsogusafn.is/myndasafn).

Features:
- Automated image and metadata extraction
- Parallel downloads using thread pool
- Automatic scrolling and pagination
- Duplicate detection
- Graceful error handling

Example:
    >>> python fast_scraper.py
    # Launches the scraper GUI
"""

import tkinter as tk
from tkinter import filedialog, scrolledtext
import threading
import os
import requests
import time
import concurrent.futures

from selenium import webdriver
from selenium.webdriver.chrome.service import Service as ChromeService
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC


def start_scraping(url, max_photos, download_dir, log_widget, stop_event):
    """
    Main scraping function that orchestrates the download process.
    
    Opens the museum website, navigates through image thumbnails, extracts image
    URLs and descriptions, and downloads files in parallel. Handles pagination
    automatically by scrolling and clicking "Show More" buttons.
    
    The scraping process:
    1. Opens the website in Chrome using Selenium
    2. Finds all image thumbnail buttons on the page
    3. For each image:
       - Clicks to open modal dialog
       - Extracts image URL and description text
       - Closes modal
       - Queues download task in thread pool
    4. Scrolls and loads more images if needed
    5. Repeats until max_photos reached or stop_event is set
    
    Downloads are performed in parallel (5 concurrent workers) for efficiency.
    
    Args:
        url (str): Target website URL to scrape
        max_photos (int): Maximum number of photos to download
        download_dir (str): Directory path to save downloaded files
        log_widget (tk.Text): Tkinter text widget for logging messages
        stop_event (threading.Event): Event to signal scraping should stop
    
    Returns:
        None: Logs progress and errors to log_widget
    
    Note:
        Requires Chrome browser and internet connection. Chrome driver is
        automatically downloaded by webdriver-manager on first run.
    """
    
    # Log lock to prevent text scrambling from multiple threads
    log_lock = threading.Lock()

    def log(message):
        """
        Thread-safe logging function for UI updates.
        
        Writes messages to the log widget with proper thread synchronization
        to prevent text scrambling from concurrent writes.
        
        Args:
            message (str): Log message to display
        """
        with log_lock:
            try:
                log_widget.config(state=tk.NORMAL)
                log_widget.insert(tk.END, message + "\n")
                log_widget.see(tk.END)
                log_widget.config(state=tk.DISABLED)
            except:
                pass

    def download_task(image_url, text_content, item_id, save_dir):
        """
        Download image and save description text file.
        
        This function runs in a thread pool for parallel downloads. It saves
        both the image file and a corresponding text file with the description.
        
        Files are saved as:
        - {item_id}.jpg: Image file
        - {item_id}.txt: Description text
        
        Args:
            image_url (str): URL of the image to download
            text_content (str): Description text to save
            item_id (str): Unique identifier for the image/item
            save_dir (str): Directory to save files to
        
        Returns:
            None: Logs success or error messages via log() function
        """
        try:
            text_filename = os.path.join(save_dir, f"{item_id}.txt")
            image_filename = os.path.join(save_dir, f"{item_id}.jpg")

            # Write Text
            with open(text_filename, 'w', encoding='utf-8') as f:
                f.write(text_content)

            # Download Image
            response = requests.get(image_url, stream=True, timeout=30)
            response.raise_for_status()
            with open(image_filename, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            log(f"✅ Saved: {item_id}")
        except Exception as e:
            log(f"❌ Error saving {item_id}: {e}")

    driver = None
    # Thread pool for parallel downloads (Speed boost!)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=5)

    try:
        log("🚀 Starting Robust Scraper...")
        log("Setting up Chrome driver...")
        
        service = ChromeService(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service)
        driver.get(url)
        log(f"Opened URL: {url}")

        downloaded_count = 0
        processed_ids = set()

        while downloaded_count < max_photos and not stop_event.is_set():
            wait = WebDriverWait(driver, 20)
            
            # 1. Find buttons
            try:
                wait.until(EC.presence_of_all_elements_located((By.CSS_SELECTOR, 'div.grid button.inline-flex')))
                image_buttons = driver.find_elements(By.CSS_SELECTOR, 'div.grid button.inline-flex')
            except Exception:
                log("No image buttons found on the page. Assuming end of content.")
                break

            # 2. Filter buttons we haven't seen
            buttons_to_process = []
            for button in image_buttons:
                try:
                    id_text = button.find_element(By.CSS_SELECTOR, 'p').text
                    if id_text and id_text not in processed_ids:
                        buttons_to_process.append((button, id_text))
                except Exception:
                    continue

            if not buttons_to_process:
                log("No new images visible. Looking for 'Show More'...")

            # 3. Process images
            for button, item_id in buttons_to_process:
                if downloaded_count >= max_photos or stop_event.is_set():
                    break
                
                try:
                    # A. Click (Browser Interaction - Sequential & Safe)
                    driver.execute_script("arguments[0].scrollIntoView(true);", button)
                    time.sleep(0.2) # Slight pause for stability
                    button.click()

                    # B. Wait for Modal
                    modal = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, 'div[role="dialog"]')))
                    
                    # C. Extract Info
                    image_element = modal.find_element(By.CSS_SELECTOR, 'img.object-contain')
                    image_url = image_element.get_attribute('src')
                    
                    details_panel = modal.find_element(By.CSS_SELECTOR, 'div.lg\\:col-span-4')
                    text_content = details_panel.text
                    
                    # Cleanup text
                    text_to_remove = "Ertu með meiri upplýsingar um þessa mynd? Sendu okkur tölvupóst á ljosmyndasafn@reykjavik.is"
                    text_content = text_content.replace(text_to_remove, "").strip()
                    
                    # D. Close Modal
                    close_button = driver.find_element(By.CSS_SELECTOR, 'button[aria-label="loka"]')
                    close_button.click()
                    wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, 'div[role="dialog"]')))

                    # E. Offload Download (Parallel Speed Boost)
                    executor.submit(download_task, image_url, text_content, item_id, download_dir)
                    
                    downloaded_count += 1
                    processed_ids.add(item_id)
                    log(f"({downloaded_count}/{max_photos}) Queued: {item_id}")

                except Exception as e:
                    log(f"Error processing {item_id}: {e}")
                    # Try to recover modal if stuck
                    try:
                        webdriver.ActionChains(driver).send_keys(u'\ue00c').perform() # Escape key
                    except:
                        pass

            if downloaded_count >= max_photos or stop_event.is_set():
                break

            # 4. Load More
            try:
                driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                time.sleep(1) 
                
                # Look for button
                load_more_xpath = "//button[contains(., 'Sækja fleiri') or contains(., 'Sækja meira')]"
                try:
                    show_more_button = driver.find_element(By.XPATH, load_more_xpath)
                    if show_more_button.is_displayed():
                        driver.execute_script("arguments[0].scrollIntoView(true);", show_more_button)
                        show_more_button.click()
                        log("Clicked 'Show More' button.")
                        time.sleep(3)
                except:
                    # If no button, just scrolling might have triggered infinite scroll
                    pass
                    
            except Exception:
                log("Could not load more content.")
                break
        
        if stop_event.is_set():
            log("Stop button pressed. Scraping halted.")
        else:
            log(f"\nFinished! Queueing complete for {downloaded_count} photos.")

    except Exception as e:
        log(f"A critical error occurred: {e}")
    finally:
        # Shutdown
        executor.shutdown(wait=False) # Don't freeze UI waiting for downloads
        if driver:
            driver.quit()
        app.start_button.config(state=tk.NORMAL)
        app.stop_button.config(state=tk.DISABLED)

class ScraperApp:
    """
    GUI application for web scraping the museum image collection.
    
    Provides a simple interface for configuring and controlling the scraping
    process. Features include folder selection, max photos input, start/stop
    controls, and a log display.
    
    Attributes:
        root (tk.Tk): Root Tkinter window
        scraper_thread (threading.Thread): Background thread running the scraper
        stop_event (threading.Event): Event to signal scraper to stop
        dir_entry (tk.Entry): Entry widget for download folder path
        max_photos_entry (tk.Entry): Entry widget for maximum photos count
        start_button (tk.Button): Button to start scraping
        stop_button (tk.Button): Button to stop scraping
        log_widget (tk.Text): Text widget displaying log messages
    
    Example:
        >>> root = tk.Tk()
        >>> app = ScraperApp(root)
        >>> root.mainloop()
    """
    
    def __init__(self, root):
        """
        Initialize the ScraperApp window.
        
        Creates all UI components including folder selection, max photos input,
        start/stop buttons, and log display area.
        
        Args:
            root (tk.Tk): Root Tkinter window instance
        """
        self.root = root
        root.title("Robust Web Scraper UI")
        root.geometry("650x500")
        self.scraper_thread = None
        self.stop_event = threading.Event()

        settings_frame = tk.Frame(root, padx=10, pady=10)
        settings_frame.pack(fill=tk.X)

        tk.Label(settings_frame, text="Download Folder:").grid(row=0, column=0, sticky="w", pady=5)
        self.dir_entry = tk.Entry(settings_frame, width=60)
        self.dir_entry.grid(row=0, column=1, padx=5)
        self.dir_entry.insert(0, os.path.join(os.getcwd(), "downloaded_photos"))
        tk.Button(settings_frame, text="Browse...", command=self.browse_folder).grid(row=0, column=2)

        tk.Label(settings_frame, text="Max Photos:").grid(row=1, column=0, sticky="w", pady=5)
        self.max_photos_entry = tk.Entry(settings_frame, width=10)
        self.max_photos_entry.grid(row=1, column=1, sticky="w", padx=5)
        self.max_photos_entry.insert(0, "3000")

        control_frame = tk.Frame(root, padx=10, pady=5)
        control_frame.pack(fill=tk.X)
        
        self.start_button = tk.Button(control_frame, text="Start Scraping", command=self.start_thread, bg="#4CAF50", fg="white", font=("Arial", 10, "bold"), width=15)
        self.start_button.pack(side=tk.LEFT, padx=10)

        self.stop_button = tk.Button(control_frame, text="Stop", command=self.stop_thread, bg="#f44336", fg="white", font=("Arial", 10, "bold"), width=15, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=10)

        log_frame = tk.Frame(root, padx=10, pady=10)
        log_frame.pack(fill=tk.BOTH, expand=True)

        tk.Label(log_frame, text="Log:").pack(anchor="w")
        self.log_widget = scrolledtext.ScrolledText(log_frame, state=tk.DISABLED, wrap=tk.WORD, height=15)
        self.log_widget.pack(fill=tk.BOTH, expand=True)
        
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def browse_folder(self):
        """
        Open folder selection dialog and update download directory.
        
        Displays a file dialog for selecting where to save downloaded images.
        Updates the directory entry field if a folder is selected.
        """
        folder_selected = filedialog.askdirectory()
        if folder_selected:
            self.dir_entry.delete(0, tk.END)
            self.dir_entry.insert(0, folder_selected)

    def start_thread(self):
        """
        Start the scraping process in a background thread.
        
        Validates inputs (max photos must be a number), creates download directory
        if it doesn't exist, and launches the scraper in a daemon thread. Updates
        UI buttons to reflect running state.
        
        Shows an error in the log if max photos is not a valid number.
        """
        try:
            max_photos = int(self.max_photos_entry.get())
            download_dir = self.dir_entry.get()
            
            if not os.path.exists(download_dir):
                os.makedirs(download_dir)

            self.start_button.config(state=tk.DISABLED)
            self.stop_button.config(state=tk.NORMAL)
            self.stop_event.clear()

            self.scraper_thread = threading.Thread(
                target=start_scraping,
                args=("https://borgarsogusafn.is/myndasafn", max_photos, download_dir, self.log_widget, self.stop_event),
                daemon=True
            )
            self.scraper_thread.start()

        except ValueError:
            self.log_widget.config(state=tk.NORMAL)
            self.log_widget.insert(tk.END, "Error: 'Max Photos' must be a number.\n")
            self.log_widget.config(state=tk.DISABLED)
            self.start_button.config(state=tk.NORMAL)
            self.stop_button.config(state=tk.DISABLED)

    def stop_thread(self):
        """
        Signal the scraper to stop gracefully.
        
        Sets the stop_event which causes the scraping loop to exit on its
        next iteration. Disables the stop button to prevent multiple clicks.
        The scraper will finish current operations and clean up resources.
        """
        if self.scraper_thread and self.scraper_thread.is_alive():
            self.stop_event.set()
            self.stop_button.config(state=tk.DISABLED)

    def on_closing(self):
        """
        Handle window close event.
        
        Stops the scraper if running and closes the window. Ensures proper
        cleanup of threads and browser resources.
        """
        self.stop_thread()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = ScraperApp(root)
    root.mainloop()
