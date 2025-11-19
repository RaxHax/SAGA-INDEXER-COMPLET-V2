"""
Main GUI Application for Image Indexing and Search

This module provides a Tkinter-based graphical user interface for the Saga Reykjavík
Image Indexer. It allows users to index images, perform semantic search, and manage
the vector database through an intuitive tabbed interface.

The application uses background threading to keep the UI responsive during heavy
operations like model loading and image indexing.

Example:
    >>> python main.py
    # Launches the GUI application
"""

import tkinter as tk
from tkinter import filedialog, scrolledtext, ttk, messagebox
import threading
import os
import queue


class IndexerApp:
    """
    Main application window for image indexing and semantic search.
    
    Provides a tabbed interface with three main sections:
    - Indexing: Index folders of images into the vector database
    - Search: Perform semantic search across indexed images
    - Manage: View statistics and manage the database
    
    The application uses thread-safe logging and background processing to maintain
    a responsive user interface during heavy operations.
    
    Attributes:
        root (tk.Tk): Root Tkinter window
        log_queue (queue.Queue): Thread-safe queue for log messages
        indexer (ImageIndexer): The image indexer instance (initialized on startup)
        is_indexing (bool): Flag indicating if indexing is in progress
        _indexer_imported (bool): Flag tracking if indexer module has been imported
        notebook (ttk.Notebook): Main tabbed interface
        folder_path (tk.StringVar): Selected folder path for indexing
        search_var (tk.StringVar): Search query text
        progress_var (tk.DoubleVar): Progress bar value (0-100)
    
    Example:
        >>> root = tk.Tk()
        >>> app = IndexerApp(root)
        >>> root.mainloop()
    """
    
    def __init__(self, root):
        """
        Initialize the IndexerApp window.
        
        Sets up the GUI interface, starts background indexer initialization,
        and begins processing the log queue. The indexer is initialized in
        a separate thread to prevent blocking the UI.
        
        Args:
            root (tk.Tk): Root Tkinter window instance
        """
        self.root = root
        self.root.title("Saga Reykjavík Image Indexer")
        self.root.geometry("800x600")
        
        # Thread-safe logging
        self.log_queue = queue.Queue()
        self.indexer = None
        self.is_indexing = False
        self._indexer_imported = False
        
        # Setup UI
        self._setup_ui()
        
        # Start checking log queue
        self.root.after(100, self.process_log_queue)
        
        # Initialize Indexer in background
        threading.Thread(target=self.init_indexer, daemon=True).start()

    def _setup_ui(self):
        """
        Build the user interface components.
        
        Creates the tabbed interface with three tabs (Indexing, Search, Manage)
        and the system log area at the bottom. All UI widgets are initialized here.
        """
        # Main Notebook (Tabs)
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # --- Tab 1: Indexing ---
        self.tab_index = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_index, text="📂 Indexing")
        
        # Indexing Controls
        idx_frame = ttk.LabelFrame(self.tab_index, text="Index New Images", padding=10)
        idx_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Label(idx_frame, text="Folder Path:").grid(row=0, column=0, sticky="w", pady=5)
        self.folder_path = tk.StringVar()
        self.folder_path.set(os.path.join(os.getcwd(), "downloaded_photos"))
        
        ttk.Entry(idx_frame, textvariable=self.folder_path, width=50).grid(row=0, column=1, padx=5)
        ttk.Button(idx_frame, text="Browse...", command=self.browse_folder).grid(row=0, column=2)
        
        self.index_btn = ttk.Button(idx_frame, text="Start Indexing", command=self.start_indexing, state=tk.DISABLED)
        self.index_btn.grid(row=1, column=0, columnspan=3, pady=10, sticky="ew")
        
        # Progress Bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(idx_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.grid(row=2, column=0, columnspan=3, sticky="ew", pady=5)
        
        # --- Tab 2: Search ---
        self.tab_search = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_search, text="🔍 Search")
        
        search_frame = ttk.Frame(self.tab_search, padding=10)
        search_frame.pack(fill=tk.X)
        
        ttk.Label(search_frame, text="Search Query:").pack(side=tk.LEFT)
        self.search_var = tk.StringVar()
        self.search_entry = ttk.Entry(search_frame, textvariable=self.search_var, width=40)
        self.search_entry.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        self.search_entry.bind("<Return>", lambda e: self.start_search())
        
        self.search_btn = ttk.Button(search_frame, text="Search", command=self.start_search, state=tk.DISABLED)
        self.search_btn.pack(side=tk.LEFT)
        
        # Results Area
        self.results_text = scrolledtext.ScrolledText(self.tab_search, height=15)
        self.results_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # --- Tab 3: Manage ---
        self.tab_manage = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_manage, text="⚙️ Manage")
        
        btn_frame = ttk.Frame(self.tab_manage, padding=20)
        btn_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Button(btn_frame, text="📊 Refresh Stats", command=self.show_stats).pack(fill=tk.X, pady=5)
        ttk.Button(btn_frame, text="🗑️ Clear Database", command=self.clear_db).pack(fill=tk.X, pady=5)
        ttk.Separator(btn_frame, orient='horizontal').pack(fill=tk.X, pady=10)
        ttk.Button(btn_frame, text="🔄 Reload Settings", command=self.reload_settings).pack(fill=tk.X, pady=5)

        # --- Log Area (Bottom) ---
        log_frame = ttk.LabelFrame(self.root, text="System Log", padding=5)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.log_widget = scrolledtext.ScrolledText(log_frame, height=8, state=tk.DISABLED)
        self.log_widget.pack(fill=tk.BOTH, expand=True)

    def log(self, message):
        """
        Add a message to the log queue for thread-safe logging.
        
        This method can be safely called from any thread. Messages are processed
        in the main thread via process_log_queue() to avoid GUI threading issues.
        
        Args:
            message (str): Log message to display
        """
        self.log_queue.put(message)

    def process_log_queue(self):
        """
        Process queued log messages and update the log widget.
        
        Called periodically via root.after() to drain the log queue and update
        the GUI log widget. This ensures thread-safe log updates.
        """
        while not self.log_queue.empty():
            msg = self.log_queue.get()
            self.log_widget.config(state=tk.NORMAL)
            self.log_widget.insert(tk.END, str(msg) + "\n")
            self.log_widget.see(tk.END)
            self.log_widget.config(state=tk.DISABLED)
        self.root.after(100, self.process_log_queue)

    def init_indexer(self):
        """
        Initialize the ImageIndexer in a background thread.
        
        Loads the ImageIndexer module and creates an instance. This is done
        in a background thread to prevent blocking the UI. On first import,
        this may take a minute as PyTorch and CLIP models are loaded.
        
        The method disables controls during initialization and re-enables them
        when ready. Errors are logged to the system log.
        """
        self.log("Initializing Indexer... (This may take a moment)")
        self.root.after(0, self.disable_controls)
        try:
            if not self._indexer_imported:
                self.log("Loading machine learning libraries (PyTorch + OpenCLIP). First run can take a minute...")
            from indexer import ImageIndexer
            self._indexer_imported = True
            self.indexer = ImageIndexer(log_callback=self.log)
            self.root.after(0, self.enable_controls)
        except Exception as e:
            self.log(f"CRITICAL ERROR: Failed to initialize indexer: {e}")

    def enable_controls(self):
        """
        Enable indexing and search buttons after indexer is ready.
        
        Called when the ImageIndexer has been successfully initialized.
        Allows users to start indexing and searching.
        """
        self.index_btn.config(state=tk.NORMAL)
        self.search_btn.config(state=tk.NORMAL)
        self.log("Indexer Ready.")

    def disable_controls(self):
        """
        Disable indexing and search buttons.
        
        Called during indexer initialization or when operations are in progress
        to prevent concurrent operations.
        """
        self.index_btn.config(state=tk.DISABLED)
        self.search_btn.config(state=tk.DISABLED)

    def browse_folder(self):
        """
        Open folder selection dialog and update folder path.
        
        Displays a file dialog for selecting a folder containing images to index.
        Updates the folder_path StringVar if a folder is selected.
        """
        path = filedialog.askdirectory()
        if path:
            self.folder_path.set(path)

    def start_indexing(self):
        """
        Start the image indexing process.
        
        Validates the folder path and starts indexing in a background thread.
        Updates UI state to prevent concurrent indexing operations. Progress
        is tracked via the progress bar.
        
        Shows an error dialog if the folder doesn't exist.
        """
        if self.is_indexing:
            return
        
        folder = self.folder_path.get()
        if not os.path.exists(folder):
            messagebox.showerror("Error", "Folder does not exist.")
            return
            
        self.is_indexing = True
        self.index_btn.config(state=tk.DISABLED)
        self.progress_var.set(0)
        
        threading.Thread(target=self.run_indexing, args=(folder,), daemon=True).start()

    def run_indexing(self, folder):
        """
        Execute indexing operation in background thread.
        
        This method runs in a separate thread to keep the UI responsive.
        It calls ImageIndexer.index_folder() with a progress callback that
        updates the progress bar.
        
        Args:
            folder (str): Path to folder containing images to index
        """
        try:
            def progress(current, total):
                pct = (current / total) * 100
                self.root.after(0, lambda: self.progress_var.set(pct))
            
            self.indexer.index_folder(folder, progress_callback=progress)
            self.root.after(0, lambda: self.progress_var.set(100))
        except Exception as e:
            self.log(f"Error during indexing: {e}")
        finally:
            self.is_indexing = False
            self.root.after(0, lambda: self.index_btn.config(state=tk.NORMAL))

    def start_search(self):
        """
        Start semantic search operation.
        
        Validates that a query has been entered and starts the search in a
        background thread. Updates UI to show "Searching..." status.
        """
        query = self.search_var.get()
        if not query:
            return
            
        self.search_btn.config(state=tk.DISABLED)
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, "Searching...\n")
        
        threading.Thread(target=self.run_search, args=(query,), daemon=True).start()

    def run_search(self, query):
        """
        Execute search operation in background thread.
        
        Performs semantic search using ImageIndexer.search() and formats
        results for display. Results are updated in the GUI thread.
        
        Args:
            query (str): Search query text
        """
        try:
            results = self.indexer.search(query)
            
            output = []
            output.append(f"Found {len(results)} results for '{query}':\n")
            output.append("-" * 50)
            
            for i, r in enumerate(results):
                score = r.score * 100
                path = r.payload.get('path', 'Unknown')
                desc = r.payload.get('description', '')[:100]
                output.append(f"{i+1}. [{score:.1f}%] {os.path.basename(path)}")
                if desc:
                    output.append(f"    Desc: {desc}...")
                output.append("")
                
            final_text = "\n".join(output)
            self.root.after(0, lambda: self._update_search_results(final_text))
            
        except Exception as e:
            self.log(f"Search error: {e}")
            self.root.after(0, lambda: self._update_search_results("Error during search."))
        finally:
            self.root.after(0, lambda: self.search_btn.config(state=tk.NORMAL))

    def _update_search_results(self, text):
        """
        Update the search results display widget.
        
        Args:
            text (str): Formatted search results text to display
        """
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, text)

    def show_stats(self):
        """
        Display database statistics in a message box.
        
        Retrieves statistics from the indexer and shows them in an info dialog.
        Shows an error dialog if statistics cannot be retrieved.
        """
        if not self.indexer:
            return
        try:
            stats = self.indexer.get_stats()
            msg = f"Collection: {self.indexer.collection_name}\n"
            msg += f"Total Points: {stats['count']}\n"
            msg += f"Vectors Count: {stats['vectors_count']}\n"
            msg += f"Status: {stats['status']}"
            messagebox.showinfo("Database Statistics", msg)
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def clear_db(self):
        """
        Clear all indexed data from the database.
        
        Shows a confirmation dialog before deleting all indexed images.
        This action is irreversible. Shows success or error dialogs as appropriate.
        """
        if messagebox.askyesno("Confirm", "Are you sure you want to delete the entire index?"):
            try:
                self.indexer.clear_database()
                messagebox.showinfo("Success", "Database cleared.")
            except Exception as e:
                messagebox.showerror("Error", str(e))

    def reload_settings(self):
        """
        Reload configuration and reinitialize the indexer.
        
        Reinitializes the ImageIndexer with settings from settings.json.
        Useful after changing configuration options like the CLIP model.
        Runs in a background thread to prevent UI blocking.
        """
        if self.indexer:
            self.log("Reloading settings...")
            threading.Thread(target=self.init_indexer, daemon=True).start()

if __name__ == "__main__":
    root = tk.Tk()
    app = IndexerApp(root)
    root.mainloop()
