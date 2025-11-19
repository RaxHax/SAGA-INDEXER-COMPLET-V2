# Saga Reykjavík Image Tools

A professional image indexing and search system for the Reykjavik Museum of Photography. This toolset enables scraping images from the museum's online collection and performing semantic search using state-of-the-art CLIP models.

## 🎯 Features

- **Web Scraping**: Automated image and description extraction from the Reykjavik Museum of Photography website
- **Semantic Search**: AI-powered image search using CLIP embeddings
- **Hybrid Search**: Combines image embeddings and text descriptions for superior search results
- **Modern GUI**: User-friendly Tkinter interface for indexing and searching
- **Vector Database**: Qdrant-based storage for efficient similarity search
- **Batch Processing**: Efficient bulk indexing with progress tracking
- **Configurable**: Extensive configuration options via JSON settings

## 📋 Table of Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Guide](#usage-guide)
- [Configuration](#configuration)
- [Architecture](#architecture)
- [API Reference](#api-reference)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## 🔧 Requirements

### System Requirements
- Python 3.8 or higher
- Windows, macOS, or Linux
- Chrome/Chromium browser (for web scraping)
- 4GB+ RAM recommended
- GPU optional but recommended for faster processing

### Python Dependencies
All dependencies are listed in `requirements.txt`:
- `torch` - PyTorch for deep learning operations
- `torchvision` - Vision utilities for PyTorch
- `open-clip-torch` - Open CLIP models for image/text embeddings
- `qdrant-client` - Vector database client
- `Pillow` - Image processing
- `selenium` - Web automation
- `webdriver-manager` - Chrome driver management
- `requests` - HTTP library

## 📦 Installation

1. **Clone or download this repository**

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation**:
   ```bash
   python -c "import torch; import open_clip; print('Installation successful!')"
   ```

## 🚀 Quick Start

### Step 1: Scrape Images

Run the web scraper to download images and descriptions:

```bash
python fast_scraper.py
```

The scraper will:
- Open a GUI window
- Allow you to specify download folder and maximum number of photos
- Automatically download images and associated descriptions
- Save files as `{id}.jpg` and `{id}.txt` pairs

### Step 2: Index Images

Launch the indexing application:

```bash
python main.py
```

The indexer will:
- Load the CLIP model (first run may take a minute)
- Display a GUI with three tabs: Indexing, Search, and Manage
- Allow you to index folders of images
- Enable semantic search capabilities

## 📖 Usage Guide

### Web Scraper (`fast_scraper.py`)

**Purpose**: Download images and metadata from the Reykjavik Museum of Photography website.

**Interface**:
- **Download Folder**: Specify where to save images (default: `./downloaded_photos`)
- **Max Photos**: Maximum number of images to download (default: 3000)
- **Start Scraping**: Begin the download process
- **Stop**: Interrupt the scraping process safely

**How it works**:
1. Opens the museum website in Chrome
2. Scans for image thumbnails on the page
3. Clicks each image to open modal with full details
4. Extracts image URL and description text
5. Downloads files in parallel (5 concurrent downloads)
6. Automatically scrolls and loads more images
7. Handles duplicates and errors gracefully

**Output**:
- Images saved as: `{item_id}.jpg`
- Descriptions saved as: `{item_id}.txt`
- Both files in the same directory

### Image Indexer (`main.py`)

**Purpose**: Create searchable vector embeddings from images and enable semantic search.

#### Indexing Tab

1. **Select Folder**: Choose the folder containing your images
   - Default: `./downloaded_photos`
   - Must contain `.jpg`, `.jpeg`, or `.png` files
   - Optionally includes `.txt` files with descriptions

2. **Start Indexing**: Process all images in the folder
   - Progress bar shows completion percentage
   - Log area displays detailed progress
   - Images are processed in batches for efficiency

**What happens during indexing**:
- Images are loaded and preprocessed
- CLIP generates vector embeddings (512+ dimensions)
- Text descriptions are embedded separately
- Vectors stored in Qdrant database
- Metadata (paths, descriptions) stored as payload

#### Search Tab

1. **Enter Query**: Type a text search query
   - Examples: "black and white portrait", "landscape with mountains", "old Reykjavik street"
   - Press Enter or click Search

2. **View Results**: See ranked search results
   - Similarity scores (0-100%)
   - Image filenames
   - Descriptions (if available)
   - Results sorted by relevance

**Search Features**:
- **Hybrid Search**: Combines image visual similarity and text description matching
- **Description Weighting**: Text matches are weighted 2x higher for better relevance
- **Multiple Vector Search**: Searches both image embeddings and description embeddings
- **Result Merging**: Intelligently combines results from both searches

#### Manage Tab

- **Refresh Stats**: View database statistics
  - Total points indexed
  - Vector count
  - Collection status

- **Clear Database**: Delete all indexed data
  - Confirmation dialog for safety
  - Recreates empty collection

- **Reload Settings**: Reload configuration from `settings.json`
  - Useful after changing model or settings
  - Reinitializes the indexer with new config

## ⚙️ Configuration

The application uses `settings.json` for configuration:

```json
{
    "storage_path": "./qdrant_storage",
    "collection_name": "image_search",
    "model_name": "xlm-roberta-base-ViT-B-32",
    "pretrained": "laion5b_s13b_b90k",
    "device": "auto",
    "scan_extensions": ["*.jpg", "*.jpeg", "*.png"],
    "default_search_limit": 20,
    "auto_save_interval": 50
}
```

### Configuration Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `storage_path` | string | `"./qdrant_storage"` | Path to Qdrant database storage |
| `collection_name` | string | `"image_search"` | Name of the Qdrant collection |
| `model_name` | string | `"xlm-roberta-base-ViT-B-32"` | CLIP model architecture |
| `pretrained` | string | `"laion5b_s13b_b90k"` | Pretrained weights identifier |
| `device` | string | `"auto"` | Device: `"auto"`, `"cpu"`, or `"cuda"` |
| `scan_extensions` | array | `["*.jpg", "*.jpeg", "*.png"]` | File extensions to index |
| `default_search_limit` | integer | `20` | Default number of search results |
| `auto_save_interval` | integer | `50` | Batch size for saving vectors |

### Model Options

Popular CLIP models you can use:

| Model Name | Embedding Size | Description |
|------------|----------------|-------------|
| `ViT-B-32` | 512 | Base model, fast and efficient |
| `xlm-roberta-base-ViT-B-32` | 512 | Multilingual support (recommended) |
| `ViT-L-14` | 768 | Large model, better accuracy |
| `ViT-H-14` | 1024 | Huge model, best accuracy (requires GPU) |

**Note**: Changing the model after indexing will require re-indexing all images due to different embedding dimensions.

## 🏗️ Architecture

### System Overview

```
┌─────────────────┐
│  fast_scraper   │  Downloads images + descriptions
│      .py        │  from museum website
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Image Files    │  {id}.jpg + {id}.txt pairs
│  (.jpg, .txt)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐      ┌──────────────┐
│   main.py       │─────▶│  ImageIndexer│
│   (GUI)         │      │   (indexer)  │
└─────────────────┘      └──────┬───────┘
                                │
                    ┌───────────┼───────────┐
                    ▼           ▼           ▼
              ┌─────────┐  ┌─────────┐  ┌─────────┐
              │  CLIP   │  │  Qdrant │  │   GUI   │
              │  Model  │  │   DB    │  │  (Tk)   │
              └─────────┘  └─────────┘  └─────────┘
```

### Component Details

#### 1. Web Scraper (`fast_scraper.py`)
- **Technology**: Selenium WebDriver + Requests
- **Parallelism**: ThreadPoolExecutor (5 workers)
- **Output**: Image files + metadata text files
- **Features**: Auto-scroll, duplicate detection, error handling

#### 2. Image Indexer (`indexer.py`)
- **Embedding Model**: Open CLIP (PyTorch)
- **Vector Database**: Qdrant (local storage)
- **Features**: 
  - Dual vector embeddings (image + description)
  - Hybrid search combining both vectors
  - Batch processing for efficiency
  - Schema migration handling

#### 3. GUI Application (`main.py`)
- **Framework**: Tkinter with ttk widgets
- **Threading**: Background processing to keep UI responsive
- **Tabs**: Indexing, Search, Manage
- **Logging**: Thread-safe queue-based logging

### Data Flow

1. **Scraping Phase**:
   ```
   Website → Selenium → Extract URLs/Text → Parallel Downloads → Local Files
   ```

2. **Indexing Phase**:
   ```
   Image Files → CLIP Encoder → Image Vectors
   Text Files → CLIP Encoder → Text Vectors
   Vectors + Metadata → Qdrant Database
   ```

3. **Search Phase**:
   ```
   Query Text → CLIP Encoder → Query Vector
   Query Vector → Qdrant Search (Image + Description) → Merge Results → Ranked Results
   ```

### Vector Storage Schema

**Qdrant Collection Structure**:
- **Collection Name**: `image_search` (configurable)
- **Vectors**: Named vectors for hybrid search
  - `image`: Visual embedding vector (512+ dims)
  - `description`: Text embedding vector (512+ dims)
- **Payload**:
  - `filename`: Image filename
  - `path`: Full file path
  - `description`: Text description
  - `folder`: Parent folder path

## 📚 API Reference

### `ImageIndexer` Class

#### Constructor
```python
ImageIndexer(config_path="settings.json", log_callback=print)
```

Creates a new ImageIndexer instance.

**Parameters**:
- `config_path` (str): Path to configuration JSON file
- `log_callback` (callable): Function to call for logging messages

#### Methods

##### `index_folder(folder_path, progress_callback=None)`
Index all images in a folder.

**Parameters**:
- `folder_path` (str): Path to folder containing images
- `progress_callback` (callable): Function called with `(current, total)` during indexing

**Returns**: `None`

##### `search(query_text, limit=None, description_weight=2.0)`
Search for images matching a text query.

**Parameters**:
- `query_text` (str): Search query text
- `limit` (int, optional): Maximum number of results (defaults to config)
- `description_weight` (float): Multiplier for description match scores (default: 2.0)

**Returns**: List of `ScoredPoint` objects with:
- `score`: Similarity score (0.0-1.0)
- `payload`: Metadata dict with `path`, `filename`, `description`, `folder`

##### `embed_image(image_path)`
Generate embedding vector for an image.

**Parameters**:
- `image_path` (str): Path to image file

**Returns**: NumPy array (embedding vector) or `None` on error

##### `embed_text(text)`
Generate embedding vector for text.

**Parameters**:
- `text` (str): Text to embed

**Returns**: NumPy array (embedding vector)

##### `get_stats()`
Get database statistics.

**Returns**: Dict with keys:
- `count`: Number of indexed points
- `status`: Collection status
- `vectors_count`: Total vector count

##### `clear_database()`
Delete all indexed data and recreate empty collection.

**Returns**: `None`

## 🔍 Troubleshooting

### Common Issues

#### 1. Slow Initial Startup
**Problem**: First launch takes a long time.

**Solution**: This is normal. The CLIP model and PyTorch libraries are loading. Subsequent searches will be faster. The delay only occurs once per session.

#### 2. Chrome Driver Errors
**Problem**: Scraper fails with Chrome/Selenium errors.

**Solution**: 
- Ensure Chrome browser is installed
- Run: `pip install --upgrade webdriver-manager`
- Check internet connection (driver downloads automatically)

#### 3. Out of Memory
**Problem**: Application crashes with memory errors.

**Solution**:
- Reduce `auto_save_interval` in `settings.json` (e.g., 25)
- Process fewer images at once
- Close other applications
- Use CPU mode: set `"device": "cpu"` in `settings.json`

#### 4. Model Download Fails
**Problem**: Error downloading CLIP model weights.

**Solution**:
- Check internet connection
- Model weights are downloaded on first use
- May require several GB of disk space
- Retry the operation

#### 5. Search Returns No Results
**Problem**: Search finds nothing even with indexed images.

**Solution**:
- Verify images were successfully indexed (check Manage tab stats)
- Ensure search query is in language model supports
- Try broader search terms
- Check log for indexing errors

#### 6. Schema Mismatch Error
**Problem**: Error about collection schema being outdated.

**Solution**: This happens when changing models. The system will automatically recreate the collection. You'll need to re-index your images.

### Performance Tips

1. **Use GPU**: Set `"device": "cuda"` if you have an NVIDIA GPU (much faster)
2. **Batch Size**: Adjust `auto_save_interval` based on available RAM
3. **Model Choice**: Smaller models (ViT-B-32) are faster but less accurate
4. **Search Limit**: Reduce `default_search_limit` for faster searches

### Getting Help

- Check the System Log in the GUI for detailed error messages
- Verify all dependencies are installed: `pip list`
- Ensure Python version is 3.8+: `python --version`

## 🤝 Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch
3. Make your changes with proper documentation
4. Test thoroughly
5. Submit a pull request

### Development Setup

```bash
# Install development dependencies
pip install -r requirements.txt

# Run tests (if available)
python -m pytest

# Format code
black *.py
```

## 📄 License

This project is provided as-is for educational and research purposes.

## 🙏 Acknowledgments

- **Open CLIP**: For the CLIP implementation and pretrained models
- **Qdrant**: For the vector database
- **Reykjavik Museum of Photography**: For providing the image collection

---

**Version**: 1.0.0  
**Last Updated**: 2024  
**Author**: Saga Reykjavík Image Tools Team
