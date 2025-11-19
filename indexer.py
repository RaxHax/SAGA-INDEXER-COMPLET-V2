"""
Image Indexer Module

This module provides the ImageIndexer class for creating vector embeddings from images
and performing semantic search using CLIP models and Qdrant vector database.

The indexer supports hybrid search by combining image visual embeddings and text
description embeddings for superior search results.

Example:
    >>> from indexer import ImageIndexer
    >>> indexer = ImageIndexer(log_callback=print)
    >>> indexer.index_folder("./images")
    >>> results = indexer.search("black and white portrait")
"""

import os
import json
import torch
import open_clip
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


class ImageIndexer:
    """
    Image indexing and semantic search using CLIP embeddings and Qdrant.
    
    This class handles the complete pipeline for indexing images with vector embeddings
    and performing semantic similarity search. It uses Open CLIP models for generating
    embeddings and Qdrant for efficient vector storage and retrieval.
    
    The indexer creates dual embeddings:
    - Image embeddings: Visual features extracted from images
    - Description embeddings: Text features from descriptions or filenames
    
    This enables hybrid search combining both visual and textual similarity.
    
    Attributes:
        config (dict): Configuration dictionary loaded from settings.json
        device (str): Computing device ('cpu' or 'cuda')
        model: CLIP model instance
        preprocess: Image preprocessing function
        tokenizer: Text tokenizer for CLIP
        embed_dim (int): Dimension of embedding vectors
        client (QdrantClient): Qdrant database client
        collection_name (str): Name of the Qdrant collection
        log (callable): Logging callback function
    
    Example:
        >>> indexer = ImageIndexer(config_path="settings.json", log_callback=print)
        >>> indexer.index_folder("./downloaded_photos", progress_callback=print_progress)
        >>> results = indexer.search("mountain landscape", limit=10)
        >>> for result in results:
        ...     print(f"Score: {result.score:.2f}, File: {result.payload['filename']}")
    """
    
    def __init__(self, config_path="settings.json", log_callback=print):
        """
        Initialize the ImageIndexer.
        
        Loads configuration, initializes CLIP model, detects embedding dimensions,
        and sets up the Qdrant database connection. The model is loaded onto the
        specified device (auto-detects CUDA if available).
        
        Args:
            config_path (str): Path to JSON configuration file. Defaults to "settings.json".
            log_callback (callable): Function to call for logging messages. 
                                    Should accept a string argument.
                                    Defaults to print.
        
        Raises:
            FileNotFoundError: If config file doesn't exist (uses defaults)
            RuntimeError: If model loading fails
            ConnectionError: If Qdrant database initialization fails
        """
        self.log = log_callback
        self.config = self._load_config(config_path)
        
        # Setup Device
        if self.config["device"] == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.config["device"]
            
        self.log(f"🚀 Initializing Engine on {self.device}...")

        # Load CLIP
        self.log(f"📦 Loading Model: {self.config['model_name']}...")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            self.config["model_name"], 
            pretrained=self.config["pretrained"]
        )
        self.model = self.model.to(self.device)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(self.config["model_name"])
        
        # Detect embedding dimension dynamically
        try:
            dummy = self.tokenizer(["test"]).to(self.device)
            with torch.no_grad():
                self.embed_dim = self.model.encode_text(dummy).shape[-1]
            self.log(f"📏 Detected embedding dimension: {self.embed_dim}")
        except:
            self.embed_dim = 512
            self.log("⚠️ Could not detect dimension, defaulting to 512")
        
        # Initialize Qdrant
        self.log(f"💾 Connecting to Database at {self.config['storage_path']}...")
        self.client = QdrantClient(path=self.config["storage_path"])
        self.collection_name = self.config["collection_name"]
        self._init_collection()
        
        self.log("✅ System Ready.")

    def _load_config(self, path):
        """
        Load configuration from JSON file with fallback to defaults.
        
        Args:
            path (str): Path to configuration JSON file.
        
        Returns:
            dict: Configuration dictionary with all required settings.
        """
        default_config = {
            "storage_path": "./qdrant_storage",
            "collection_name": "image_search",
            "model_name": "ViT-B-32",
            "pretrained": "laion2b_s34b_b79k",
            "device": "auto",
            "scan_extensions": ["*.jpg", "*.jpeg", "*.png"],
            "default_search_limit": 20,
            "auto_save_interval": 50
        }
        
        if os.path.exists(path):
            try:
                with open(path, 'r') as f:
                    user_config = json.load(f)
                    default_config.update(user_config)
            except Exception as e:
                self.log(f"⚠️ Error loading settings.json: {e}. Using defaults.")
        
        return default_config

    def _init_collection(self):
        """
        Initialize or validate Qdrant collection schema.
        
        Creates a new collection if it doesn't exist, or validates that the
        existing collection has the correct schema (named vectors for hybrid search).
        Automatically recreates the collection if schema is incompatible (e.g., 
        after changing the CLIP model which changes embedding dimensions).
        
        The collection uses named vectors:
        - "image": Visual embedding vector
        - "description": Text embedding vector
        
        Both vectors use COSINE distance for similarity calculation.
        """
        try:
            info = self.client.get_collection(self.collection_name)
            
            # Check if schema is compatible (needs named vectors)
            # If vectors config is not a dict, or missing our keys, we need to recreate.
            is_compatible = False
            vectors_config = info.config.params.vectors
            
            if isinstance(vectors_config, dict):
                if "image" in vectors_config and "description" in vectors_config:
                    # Check if existing dimension matches new model
                    if vectors_config["image"].size == self.embed_dim:
                        is_compatible = True
            
            if not is_compatible:
                self.log(f"⚠️ Collection '{self.collection_name}' has outdated schema. Recreating for hybrid search...")
                self.client.delete_collection(self.collection_name)
                raise Exception("Schema mismatch - triggering recreation")
                
        except Exception:
            self.log(f"🆕 Creating new collection: {self.collection_name}")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "image": VectorParams(size=self.embed_dim, distance=Distance.COSINE),
                    "description": VectorParams(size=self.embed_dim, distance=Distance.COSINE),
                }
            )

    def embed_image(self, image_path):
        """
        Generate embedding vector for an image.
        
        Loads an image, preprocesses it, and generates a normalized embedding vector
        using the CLIP vision encoder. The vector is L2-normalized for cosine similarity.
        
        Args:
            image_path (str): Path to the image file (supports common formats: JPG, PNG, etc.)
        
        Returns:
            numpy.ndarray: Normalized embedding vector of shape (embed_dim,)
            None: If image cannot be loaded or processed (logs error)
        
        Example:
            >>> embedding = indexer.embed_image("photo.jpg")
            >>> if embedding is not None:
            ...     print(f"Embedding shape: {embedding.shape}")
        """
        try:
            image = Image.open(image_path).convert('RGB')
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                image_features = self.model.encode_image(image_input)
                image_features /= image_features.norm(dim=-1, keepdim=True)
            return image_features.cpu().numpy()[0]
        except (UnidentifiedImageError, OSError):
            # self.log(f"⚠️ Skipped invalid image: {image_path}")
            return None
        except Exception as e:
            self.log(f"❌ Error processing {image_path}: {e}")
            return None

    def embed_text(self, text):
        """
        Generate embedding vector for text.
        
        Tokenizes text and generates a normalized embedding vector using the CLIP
        text encoder. The vector is L2-normalized for cosine similarity.
        
        Args:
            text (str): Text string to embed. Can be any natural language text.
        
        Returns:
            numpy.ndarray: Normalized embedding vector of shape (embed_dim,)
        
        Example:
            >>> query_vector = indexer.embed_text("black and white portrait")
            >>> print(f"Query embedding shape: {query_vector.shape}")
        """
        text_input = self.tokenizer([text]).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(text_input)
            text_features /= text_features.norm(dim=-1, keepdim=True)
        return text_features.cpu().numpy()[0]

    def index_folder(self, folder_path, progress_callback=None):
        """
        Index all images in a folder into the vector database.
        
        Scans a folder recursively for image files matching configured extensions,
        generates embeddings for each image and its description (if available),
        and stores them in Qdrant. Processes images in batches for efficiency.
        
        For each image:
        - Generates visual embedding from the image
        - Reads description from matching .txt file (same name as image)
        - Generates text embedding from description or filename
        - Stores both embeddings with metadata in Qdrant
        
        Args:
            folder_path (str): Path to folder containing images to index.
            progress_callback (callable, optional): Function called during indexing
                with (current_index, total_count) tuple. Defaults to None.
        
        Returns:
            None: Logs results via log_callback.
        
        Example:
            >>> def progress(current, total):
            ...     print(f"Progress: {current}/{total}")
            >>> indexer.index_folder("./images", progress_callback=progress)
        """
        folder = Path(folder_path)
        if not folder.exists():
            self.log(f"❌ Folder not found: {folder_path}")
            return

        self.log(f"🔎 Scanning {folder_path}...")
        image_files = []
        for ext in self.config["scan_extensions"]:
            image_files.extend(folder.rglob(ext))
        
        image_files = list(set(image_files))
        total = len(image_files)
        self.log(f"📋 Found {total} images. Indexing...")
        
        points = []
        batch_size = self.config["auto_save_interval"]
        
        # Get current count to use as ID offset
        current_count = self.client.get_collection(self.collection_name).points_count
        
        for idx, img_path in enumerate(image_files):
            if progress_callback:
                progress_callback(idx, total)

            embedding = self.embed_image(str(img_path))
            if embedding is None:
                continue
                
            # Try to read description
            desc = "No description"
            txt_path = img_path.with_suffix('.txt')
            if txt_path.exists():
                desc = txt_path.read_text(encoding='utf-8').strip()

            # Generate description embedding
            # If no description, use filename as fallback for text embedding to provide some semantic signal
            text_for_embedding = desc if desc != "No description" else img_path.name
            desc_embedding = self.embed_text(text_for_embedding)

            point = PointStruct(
                id=current_count + idx,
                vector={
                    "image": embedding.tolist(),
                    "description": desc_embedding.tolist()
                },
                payload={
                    "filename": img_path.name,
                    "path": str(img_path.absolute()),
                    "description": desc,
                    "folder": str(img_path.parent)
                }
            )
            points.append(point)
            
            if len(points) >= batch_size:
                self.client.upsert(collection_name=self.collection_name, points=points)
                points = []
                self.log(f"   Processed {idx+1}/{total} ({(idx+1)/total*100:.1f}%)")

        if points:
            self.client.upsert(collection_name=self.collection_name, points=points)
            
        self.log(f"✅ Indexing complete. Added {len(image_files)} images.")

    def search(self, query_text, limit=None, description_weight=2.0):
        """
        Perform hybrid semantic search across indexed images.
        
        Searches using both image and description embeddings, then merges and
        ranks results. This hybrid approach provides superior results by combining
        visual similarity (text-to-image) with textual similarity (text-to-text).
        
        Search process:
        1. Embed query text into vector
        2. Search against image embeddings (visual similarity)
        3. Search against description embeddings (textual similarity)
        4. Apply weight multiplier to description matches (default: 2.0x)
        5. Merge results, keeping highest scores for duplicates
        6. Sort by score and return top N results
        
        Args:
            query_text (str): Natural language search query (e.g., "mountain landscape")
            limit (int, optional): Maximum number of results to return. 
                                   Defaults to config["default_search_limit"].
            description_weight (float, optional): Multiplier for description match scores.
                                                  Higher values prioritize text matches.
                                                  Defaults to 2.0.
        
        Returns:
            list: List of ScoredPoint objects, sorted by similarity score (descending).
                  Each ScoredPoint contains:
                  - score (float): Similarity score (0.0-1.0, higher is better)
                  - payload (dict): Metadata with keys:
                    - "filename": Image filename
                    - "path": Full file path
                    - "description": Text description
                    - "folder": Parent folder path
        
        Example:
            >>> results = indexer.search("black and white portrait", limit=10)
            >>> for i, result in enumerate(results, 1):
            ...     print(f"{i}. {result.payload['filename']} (score: {result.score:.3f})")
        """
        if limit is None:
            limit = self.config["default_search_limit"]
            
        vector = self.embed_text(query_text)
        query_vector = vector.tolist()
        
        # Search both vectors (image and description)
        # 1. Search against image embeddings (Text-to-Image)
        # Note: passing tuple ("vector_name", vector) for named vectors
        results_img = self.client.search(
            collection_name=self.collection_name,
            query_vector=("image", query_vector),
            limit=limit
        )
        
        # 2. Search against description embeddings (Text-to-Text)
        results_desc = self.client.search(
            collection_name=self.collection_name,
            query_vector=("description", query_vector),
            limit=limit
        )
        
        # Merge results based on highest score
        combined_results = {}
        
        for r in results_img:
            combined_results[r.id] = r
            
        for r in results_desc:
            # Apply weight to description matches to prioritize high-quality text
            r.score *= description_weight
            
            if r.id in combined_results:
                # Keep the higher score
                if r.score > combined_results[r.id].score:
                    combined_results[r.id] = r
            else:
                combined_results[r.id] = r
                
        # Convert back to list and sort
        final_results = list(combined_results.values())
        final_results.sort(key=lambda x: x.score, reverse=True)
        
        return final_results[:limit]

    def get_stats(self):
        """
        Get statistics about the indexed database.
        
        Retrieves information about the Qdrant collection including total number
        of indexed points, collection status, and vector counts.
        
        Returns:
            dict: Statistics dictionary with keys:
                - "count" (int): Total number of indexed points/images
                - "status" (str): Collection status (e.g., "green", "yellow", "red")
                - "vectors_count" (int): Total number of vectors (count * 2 for dual embeddings)
        
        Example:
            >>> stats = indexer.get_stats()
            >>> print(f"Indexed {stats['count']} images")
            >>> print(f"Status: {stats['status']}")
        """
        info = self.client.get_collection(self.collection_name)
        return {
            "count": info.points_count,
            "status": info.status,
            "vectors_count": info.vectors_count
        }

    def clear_database(self):
        """
        Delete all indexed data and recreate empty collection.
        
        Permanently removes all indexed images from the database and recreates
        an empty collection with the correct schema. This action cannot be undone.
        
        Use this when:
        - Starting fresh with a new dataset
        - Changing CLIP models (requires re-indexing)
        - Resolving database corruption issues
        
        Returns:
            None: Logs confirmation via log_callback.
        
        Warning:
            This operation is irreversible. All indexed data will be lost.
        
        Example:
            >>> indexer.clear_database()
            >>> # Now ready to index fresh data
        """
        self.client.delete_collection(self.collection_name)
        self._init_collection()
        self.log("🗑️ Database cleared.")
