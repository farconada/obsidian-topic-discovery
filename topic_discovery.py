#!/usr/bin/env python3
"""
Topic Discovery Pipeline for Obsidian Vaults
=============================================

Discovers latent topics in your Obsidian notes using:
- Semantic embeddings (multilingual sentence transformers)
- UMAP dimensionality reduction
- HDBSCAN clustering
- BERTopic for topic modeling
- LLM-powered topic naming via OpenRouter

Usage:
    python topic_discovery.py --config config.yaml
    python topic_discovery.py --vault /path/to/vault --max-topics 10

Requirements:
    pip install -r requirements.txt
    
For GPU acceleration (recommended):
    Ensure CUDA is available and sentence-transformers will use it automatically.
"""

import os
import sys
import re
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional
from dataclasses import dataclass, field

import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm

# ML imports
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer

# Visualization
import plotly.io as pio

# Optional frontmatter
try:
    import frontmatter
    FRONTMATTER_AVAILABLE = True
except ImportError:
    FRONTMATTER_AVAILABLE = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


SPANISH_STOPWORDS = [
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "como", "con", "contra",
    "cual", "cuando", "de", "del", "desde", "donde", "durante", "e", "el", "ella",
    "ellas", "ellos", "en", "entre", "era", "erais", "eran", "eras", "eres", "es",
    "esa", "esas", "ese", "eso", "esos", "esta", "estado", "estar", "estas", "este",
    "esto", "estos", "estoy", "fue", "fuera", "fueron", "fui", "fuimos", "ha", "hace",
    "haceis", "hacemos", "hacen", "hacer", "haces", "hacia", "hago", "han", "hasta",
    "hay", "haya", "he", "hecho", "hemos", "hube", "hubo", "la", "las", "le", "les",
    "lo", "los", "mas", "me", "mi", "mia", "mias", "mientras", "mio", "mios", "mis",
    "mucho", "muy", "nada", "ni", "no", "nos", "nosotras", "nosotros", "nuestra",
    "nuestras", "nuestro", "nuestros", "o", "os", "otra", "otras", "otro", "otros",
    "para", "pero", "poco", "por", "porque", "que", "quien", "quienes", "se", "sea",
    "sean", "segun", "ser", "sera", "si", "sido", "siempre", "siendo", "sin", "so",
    "sobre", "sois", "somos", "son", "soy", "su", "sus", "suya", "suyas", "suyo",
    "suyos", "tal", "tambien", "tan", "tanto", "te", "teneis", "tenemos", "tener",
    "tengo", "ti", "tiene", "tienen", "toda", "todas", "todavia", "todo", "todos",
    "tu", "tus", "tuya", "tuyas", "tuyo", "tuyos", "un", "una", "unas", "uno", "unos",
    "vosotras", "vosotros", "vuestra", "vuestras", "vuestro", "vuestros", "y", "ya", "yo",
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "is", "was", "are", "were", "been", "be", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might", "must",
    "shall", "can", "this", "that", "these", "those", "it", "its", "you", "your",
    "we", "our", "they", "their", "he", "she", "his", "her", "i", "me", "my"
]


def get_stopwords(language: str) -> list:
    """Get stopwords list for the specified language."""
    if language.lower() in ["spanish", "es", "español"]:
        return SPANISH_STOPWORDS
    elif language.lower() in ["english", "en"]:
        return "english"
    else:
        return SPANISH_STOPWORDS


@dataclass
class TopicDiscoveryConfig:
    """Configuration for topic discovery pipeline."""
    
    # Vault settings
    vault_path: str = ""
    file_pattern: str = "**/*.md"
    exclude_patterns: list = field(default_factory=lambda: [".obsidian/**", ".trash/**"])
    
    # Embedding settings
    embedding_model: str = "intfloat/multilingual-e5-large"
    embedding_batch_size: int = 32
    embedding_device: str = "cuda"
    query_prefix: str = "query: "
    
    # Topic settings
    max_topics: int = 10
    min_topic_size: int = 30
    max_topics_per_doc: int = 3
    min_similarity: float = 0.3
    
    # UMAP settings
    umap_n_neighbors: int = 15
    umap_n_components: int = 10
    umap_min_dist: float = 0.0
    umap_metric: str = "cosine"
    
    # HDBSCAN settings
    hdbscan_min_cluster_size: int = 30
    hdbscan_min_samples: int = 10
    hdbscan_cluster_selection_method: str = "eom"
    
    # Seed topics
    seed_topics: list = field(default_factory=list)
    use_zeroshot: bool = False
    
    # LLM settings
    llm_enabled: bool = True
    llm_provider: str = "openrouter"
    llm_api_key: str = ""
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_model: str = "anthropic/claude-3-haiku"
    llm_docs_per_topic: int = 5
    llm_prompt_template: str = ""
    
    # Output settings
    output_directory: str = "./output"
    save_embeddings: bool = True
    save_model: bool = True
    generate_visualizations: bool = True
    update_frontmatter: bool = False
    visualizations: list = field(default_factory=lambda: [
        "topics", "hierarchy", "barchart", "documents", "heatmap"
    ])
    
    # Language settings
    primary_language: str = "es"
    stopwords_language: str = "spanish"
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> "TopicDiscoveryConfig":
        """Load configuration from YAML file."""
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        config = cls()
        
        # Vault settings
        if 'vault' in data:
            config.vault_path = data['vault'].get('path', config.vault_path)
            config.file_pattern = data['vault'].get('file_pattern', config.file_pattern)
            config.exclude_patterns = data['vault'].get('exclude_patterns', config.exclude_patterns)
        
        # Embedding settings
        if 'embedding' in data:
            config.embedding_model = data['embedding'].get('model', config.embedding_model)
            config.embedding_batch_size = data['embedding'].get('batch_size', config.embedding_batch_size)
            config.embedding_device = data['embedding'].get('device', config.embedding_device)
            config.query_prefix = data['embedding'].get('query_prefix', config.query_prefix)
        
        # Topic settings
        if 'topics' in data:
            config.max_topics = data['topics'].get('max_topics', config.max_topics)
            config.min_topic_size = data['topics'].get('min_topic_size', config.min_topic_size)
            config.max_topics_per_doc = data['topics'].get('max_topics_per_doc', config.max_topics_per_doc)
            config.min_similarity = data['topics'].get('min_similarity', config.min_similarity)
        
        # UMAP settings
        if 'umap' in data:
            config.umap_n_neighbors = data['umap'].get('n_neighbors', config.umap_n_neighbors)
            config.umap_n_components = data['umap'].get('n_components', config.umap_n_components)
            config.umap_min_dist = data['umap'].get('min_dist', config.umap_min_dist)
            config.umap_metric = data['umap'].get('metric', config.umap_metric)
        
        # HDBSCAN settings
        if 'hdbscan' in data:
            config.hdbscan_min_cluster_size = data['hdbscan'].get('min_cluster_size', config.hdbscan_min_cluster_size)
            config.hdbscan_min_samples = data['hdbscan'].get('min_samples', config.hdbscan_min_samples)
            config.hdbscan_cluster_selection_method = data['hdbscan'].get('cluster_selection_method', config.hdbscan_cluster_selection_method)
        
        # Seed topics
        config.seed_topics = data.get('seed_topics', config.seed_topics)
        config.use_zeroshot = data.get('use_zeroshot', config.use_zeroshot)
        
        # LLM settings
        if 'llm' in data:
            config.llm_enabled = data['llm'].get('enabled', config.llm_enabled)
            config.llm_provider = data['llm'].get('provider', config.llm_provider)
            api_key = data['llm'].get('api_key', '')
            # Support environment variable substitution
            if api_key.startswith('${') and api_key.endswith('}'):
                env_var = api_key[2:-1]
                config.llm_api_key = os.environ.get(env_var, '')
            else:
                config.llm_api_key = api_key
            config.llm_base_url = data['llm'].get('base_url', config.llm_base_url)
            config.llm_model = data['llm'].get('model', config.llm_model)
            config.llm_docs_per_topic = data['llm'].get('docs_per_topic', config.llm_docs_per_topic)
            config.llm_prompt_template = data['llm'].get('prompt_template', config.llm_prompt_template)
        
        # Output settings
        if 'output' in data:
            config.output_directory = data['output'].get('directory', config.output_directory)
            config.save_embeddings = data['output'].get('save_embeddings', config.save_embeddings)
            config.save_model = data['output'].get('save_model', config.save_model)
            config.generate_visualizations = data['output'].get('generate_visualizations', config.generate_visualizations)
            config.update_frontmatter = data['output'].get('update_frontmatter', config.update_frontmatter)
            config.visualizations = data['output'].get('visualizations', config.visualizations)
        
        # Language settings
        if 'language' in data:
            config.primary_language = data['language'].get('primary', config.primary_language)
            config.stopwords_language = data['language'].get('stopwords', config.stopwords_language)
        
        return config


def extract_text_from_markdown(content: str) -> str:
    """Extract clean text from markdown, removing code and YAML frontmatter."""
    # Remove YAML frontmatter
    content = re.sub(r'^---\n.*?\n---\n', '', content, flags=re.DOTALL)
    
    # Remove code blocks
    content = re.sub(r'```.*?```', '', content, flags=re.DOTALL)
    content = re.sub(r'`[^`]+`', '', content)
    
    # Remove image links
    content = re.sub(r'!\[\[.*?\]\]', '', content)
    content = re.sub(r'!\[.*?\]\(.*?\)', '', content)
    
    # Convert internal links [[note]] to text
    content = re.sub(r'\[\[([^\]|]+)(\|[^\]]+)?\]\]', r'\1', content)
    
    # Remove external links but keep text
    content = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', content)
    
    # Remove markdown headers but keep text
    content = re.sub(r'^#{1,6}\s+', '', content, flags=re.MULTILINE)
    
    # Remove emphasis
    content = re.sub(r'\*\*([^*]+)\*\*', r'\1', content)
    content = re.sub(r'\*([^*]+)\*', r'\1', content)
    content = re.sub(r'__([^_]+)__', r'\1', content)
    content = re.sub(r'_([^_]+)_', r'\1', content)
    
    return content.strip()


def load_documents(config: TopicDiscoveryConfig) -> tuple[list[str], list[str], list[dict]]:
    """
    Load and preprocess documents from the vault.
    
    Returns:
        texts: List of cleaned text content
        filepaths: List of file paths
        metadata: List of metadata dicts
    """
    vault = Path(config.vault_path)
    if not vault.exists():
        raise ValueError(f"Vault path does not exist: {config.vault_path}")
    
    texts = []
    filepaths = []
    metadata = []
    
    # Find all markdown files
    md_files = list(vault.glob(config.file_pattern))
    
    logger.info(f"Found {len(md_files)} markdown files")
    
    for md_file in tqdm(md_files, desc="Loading documents"):
        # Check exclusion patterns
        relative_path = str(md_file.relative_to(vault))
        
        excluded = False
        for pattern in config.exclude_patterns:
            if Path(relative_path).match(pattern):
                excluded = True
                break
        
        if excluded:
            continue
        
        # Skip hidden files/folders
        if any(part.startswith('.') for part in md_file.parts):
            continue
        
        try:
            content = md_file.read_text(encoding='utf-8')
        except Exception as e:
            logger.warning(f"Error reading {md_file}: {e}")
            continue
        
        # Extract clean text
        clean_text = extract_text_from_markdown(content)
        
        # Skip empty documents
        if len(clean_text.strip()) < 50:  # Minimum 50 chars
            continue
        
        texts.append(clean_text)
        filepaths.append(str(md_file.relative_to(vault)))
        metadata.append({
            "path": str(md_file.relative_to(vault)),
            "title": md_file.stem,
            "folder": str(md_file.parent.relative_to(vault)),
            "char_count": len(clean_text),
            "word_count": len(clean_text.split()),
        })
    
    logger.info(f"Loaded {len(texts)} documents after filtering")
    return texts, filepaths, metadata


def create_embeddings(
    texts: list[str],
    config: TopicDiscoveryConfig,
    cache_path: Optional[str] = None
) -> np.ndarray:
    """
    Generate embeddings for documents using sentence transformers.
    
    Args:
        texts: List of document texts
        config: Configuration object
        cache_path: Optional path to load/save embeddings
    
    Returns:
        embeddings: numpy array of shape (n_docs, embedding_dim)
    """
    import torch
    
    # Check cache
    if cache_path and Path(cache_path).exists():
        logger.info(f"Loading cached embeddings from {cache_path}")
        return np.load(cache_path)
    
    # Determine device - auto-detect if cuda requested but not available
    device = config.embedding_device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available, falling back to CPU")
        device = "cpu"
    
    logger.info(f"Loading embedding model: {config.embedding_model}")
    logger.info(f"Using device: {device}")
    model = SentenceTransformer(config.embedding_model, device=device)
    
    # For E5 models, add query prefix
    if config.query_prefix and "e5" in config.embedding_model.lower():
        texts_to_embed = [f"{config.query_prefix}{text}" for text in texts]
    else:
        texts_to_embed = texts
    
    logger.info(f"Generating embeddings for {len(texts)} documents...")
    embeddings = model.encode(
        texts_to_embed,
        batch_size=config.embedding_batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    
    # Save cache
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)
        logger.info(f"Saved embeddings to {cache_path}")
    
    return embeddings


def create_embeddings_with_model(
    texts: list[str],
    model: SentenceTransformer,
    config: TopicDiscoveryConfig,
    cache_path: Optional[str] = None
) -> np.ndarray:
    """
    Generate embeddings for documents using a provided sentence transformer model.
    
    Args:
        texts: List of document texts
        model: Pre-loaded SentenceTransformer model
        config: Configuration object
        cache_path: Optional path to load/save embeddings
    
    Returns:
        embeddings: numpy array of shape (n_docs, embedding_dim)
    """
    # Check cache
    if cache_path and Path(cache_path).exists():
        logger.info(f"Loading cached embeddings from {cache_path}")
        return np.load(cache_path)
    
    # For E5 models, add query prefix
    if config.query_prefix and "e5" in config.embedding_model.lower():
        texts_to_embed = [f"{config.query_prefix}{text}" for text in texts]
    else:
        texts_to_embed = texts
    
    logger.info(f"Generating embeddings for {len(texts)} documents...")
    embeddings = model.encode(
        texts_to_embed,
        batch_size=config.embedding_batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    
    # Save cache
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)
        logger.info(f"Saved embeddings to {cache_path}")
    
    return embeddings


def get_llm_topic_names(
    topic_model: BERTopic,
    texts: list[str],
    config: TopicDiscoveryConfig
) -> dict[int, tuple[str, str]]:
    """
    Use LLM to generate descriptive topic names.
    
    Returns:
        Dict mapping topic_id -> (name, description)
    """
    if not config.llm_enabled or not config.llm_api_key:
        logger.warning("LLM naming disabled or no API key provided")
        return {}
    
    try:
        from openai import OpenAI
    except ImportError:
        logger.error("openai package not installed. Run: pip install openai")
        return {}
    
    client = OpenAI(
        api_key=config.llm_api_key,
        base_url=config.llm_base_url
    )
    
    topic_names = {}
    topic_info = topic_model.get_topic_info()
    
    # Skip outlier topic (-1)
    topics_to_name = [t for t in topic_info['Topic'].tolist() if t != -1]
    
    logger.info(f"Generating LLM names for {len(topics_to_name)} topics...")
    
    default_prompt = """Analiza los siguientes documentos representativos de un tema y las palabras clave asociadas.

Documentos:
{docs}

Palabras clave: {keywords}

Genera:
1. Un nombre corto para el tema (2-4 palabras, específico, no genérico)
2. Una descripción de una línea

Responde en formato:
NOMBRE: [nombre del tema]
DESCRIPCIÓN: [descripción breve]"""
    
    prompt_template = config.llm_prompt_template or default_prompt
    
    for topic_id in tqdm(topics_to_name, desc="Naming topics with LLM"):
        # Get representative documents
        rep_docs = topic_model.get_representative_docs(topic_id)
        if not rep_docs:
            continue
        
        # Get top keywords
        topic_words = topic_model.get_topic(topic_id)
        keywords = ", ".join([word for word, _ in topic_words[:10]])
        
        # Format documents
        docs_text = "\n\n---\n\n".join([
            f"[Documento {i+1}]: {doc[:500]}..." if len(doc) > 500 else f"[Documento {i+1}]: {doc}"
            for i, doc in enumerate(rep_docs[:config.llm_docs_per_topic])
        ])
        
        # Build prompt
        prompt = prompt_template.format(
            docs=docs_text,
            keywords=keywords,
            language=config.primary_language
        )
        
        try:
            response = client.chat.completions.create(
                model=config.llm_model,
                messages=[
                    {"role": "system", "content": "Eres un experto en análisis de texto y categorización temática."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=150,
                temperature=0.3
            )
            
            result = response.choices[0].message.content
            
            # Parse response
            name_match = re.search(r'NOMBRE:\s*(.+)', result)
            desc_match = re.search(r'DESCRIPCIÓN:\s*(.+)', result)
            
            name = name_match.group(1).strip() if name_match else f"Topic {topic_id}"
            description = desc_match.group(1).strip() if desc_match else ""
            
            topic_names[topic_id] = (name, description)
            
        except Exception as e:
            logger.warning(f"Error naming topic {topic_id}: {e}")
            topic_names[topic_id] = (f"Topic {topic_id}", "")
    
    return topic_names


def run_topic_discovery(config: TopicDiscoveryConfig) -> dict:
    """
    Main topic discovery pipeline.
    
    Returns:
        Results dictionary with topics, assignments, and metadata
    """
    # Create output directory
    output_dir = Path(config.output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load documents
    logger.info("Loading documents...")
    texts, filepaths, metadata = load_documents(config)
    
    if len(texts) < config.min_topic_size * 2:
        raise ValueError(f"Not enough documents ({len(texts)}) for meaningful clustering. "
                        f"Need at least {config.min_topic_size * 2}.")
    
    import torch
    device = config.embedding_device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available, falling back to CPU")
        device = "cpu"
    
    logger.info(f"Loading embedding model: {config.embedding_model}")
    logger.info(f"Using device: {device}")
    embedding_model = SentenceTransformer(config.embedding_model, device=device)
    
    embeddings_cache = output_dir / "embeddings.npy" if config.save_embeddings else None
    embeddings = create_embeddings_with_model(texts, embedding_model, config, str(embeddings_cache) if embeddings_cache else None)
    
    logger.info(f"Embeddings shape: {embeddings.shape}")
    
    # Configure UMAP
    umap_model = UMAP(
        n_neighbors=config.umap_n_neighbors,
        n_components=config.umap_n_components,
        min_dist=config.umap_min_dist,
        metric=config.umap_metric,
        random_state=42
    )
    
    # Configure vectorizer for c-TF-IDF
    stopwords = get_stopwords(config.stopwords_language)
    min_df_value = 2 if len(texts) > 100 else 1
    vectorizer_model = CountVectorizer(
        stop_words=stopwords,
        ngram_range=(1, 2),
        min_df=min_df_value
    )
    
    # Configure HDBSCAN
    effective_min_cluster_size = min(config.hdbscan_min_cluster_size, max(5, len(texts) // 10))
    hdbscan_model = HDBSCAN(
        min_cluster_size=effective_min_cluster_size,
        min_samples=min(config.hdbscan_min_samples, effective_min_cluster_size // 2 + 1),
        cluster_selection_method=config.hdbscan_cluster_selection_method,
        prediction_data=True
    )
    
    # Configure representation models
    representation_models = [
        KeyBERTInspired(),
        MaximalMarginalRelevance(diversity=0.3)
    ]
    
    # Build BERTopic model
    logger.info("Building BERTopic model...")
    
    bertopic_kwargs = {
        "embedding_model": embedding_model,
        "umap_model": umap_model,
        "hdbscan_model": hdbscan_model,
        "vectorizer_model": vectorizer_model,
        "representation_model": representation_models,
        "nr_topics": config.max_topics if config.max_topics else "auto",
        "top_n_words": 10,
        "verbose": True
    }
    
    # Add seed topics if provided
    if config.seed_topics and config.use_zeroshot:
        logger.info(f"Using zero-shot classification with {len(config.seed_topics)} seed topics")
        bertopic_kwargs["zeroshot_topic_list"] = config.seed_topics
        bertopic_kwargs["zeroshot_min_similarity"] = config.min_similarity
    elif config.seed_topics:
        logger.info(f"Using guided topic modeling with {len(config.seed_topics)} seed topics")
        bertopic_kwargs["seed_topic_list"] = config.seed_topics
    
    topic_model = BERTopic(**bertopic_kwargs)
    
    # Fit the model
    logger.info("Fitting topic model...")
    topics, probs = topic_model.fit_transform(texts, embeddings)
    
    # Get topic info
    topic_info = topic_model.get_topic_info()
    logger.info(f"Discovered {len(topic_info) - 1} topics (excluding outliers)")
    
    # Generate LLM topic names
    topic_names = {}
    if config.llm_enabled:
        topic_names = get_llm_topic_names(topic_model, texts, config)
    
    # Generate visualizations
    if config.generate_visualizations:
        logger.info("Generating visualizations...")
        vis_dir = output_dir / "visualizations"
        vis_dir.mkdir(exist_ok=True)
        
        try:
            if "topics" in config.visualizations:
                fig = topic_model.visualize_topics()
                fig.write_html(str(vis_dir / "intertopic_distance_map.html"))
                logger.info("  - Saved intertopic distance map")
        except Exception as e:
            logger.warning(f"Could not generate topics visualization: {e}")
        
        try:
            if "hierarchy" in config.visualizations:
                fig = topic_model.visualize_hierarchy()
                fig.write_html(str(vis_dir / "topic_hierarchy.html"))
                logger.info("  - Saved topic hierarchy")
        except Exception as e:
            logger.warning(f"Could not generate hierarchy visualization: {e}")
        
        try:
            if "barchart" in config.visualizations:
                fig = topic_model.visualize_barchart(top_n_topics=min(15, len(topic_info)-1))
                fig.write_html(str(vis_dir / "topic_barchart.html"))
                logger.info("  - Saved topic barchart")
        except Exception as e:
            logger.warning(f"Could not generate barchart visualization: {e}")
        
        try:
            if "documents" in config.visualizations:
                # Reduce to 2D for visualization
                reduced_embeddings = UMAP(n_components=2, random_state=42).fit_transform(embeddings)
                fig = topic_model.visualize_documents(
                    texts, 
                    reduced_embeddings=reduced_embeddings,
                    hide_annotations=True
                )
                fig.write_html(str(vis_dir / "document_clusters.html"))
                logger.info("  - Saved document clusters")
        except Exception as e:
            logger.warning(f"Could not generate documents visualization: {e}")
        
        try:
            if "heatmap" in config.visualizations:
                fig = topic_model.visualize_heatmap()
                fig.write_html(str(vis_dir / "topic_similarity_heatmap.html"))
                logger.info("  - Saved topic similarity heatmap")
        except Exception as e:
            logger.warning(f"Could not generate heatmap visualization: {e}")
    
    # Save model
    if config.save_model:
        model_path = output_dir / "bertopic_model"
        topic_model.save(str(model_path), serialization="safetensors", save_ctfidf=True)
        logger.info(f"Saved model to {model_path}")
    
    # Build results
    results = {
        "config": {
            "vault_path": config.vault_path,
            "embedding_model": config.embedding_model,
            "max_topics": config.max_topics,
            "timestamp": datetime.now().isoformat()
        },
        "summary": {
            "total_documents": len(texts),
            "topics_discovered": len(topic_info) - 1,  # Exclude outliers
            "outlier_documents": sum(1 for t in topics if t == -1)
        },
        "topics": [],
        "documents": []
    }
    
    # Add topic details
    for _, row in topic_info.iterrows():
        topic_id = row['Topic']
        if topic_id == -1:
            continue
        
        llm_name, llm_desc = topic_names.get(topic_id, (None, None))
        
        topic_data = {
            "id": topic_id,
            "name": llm_name or f"Topic {topic_id}",
            "description": llm_desc or "",
            "count": row['Count'],
            "keywords": [word for word, _ in topic_model.get_topic(topic_id)[:10]],
            "representative_docs": topic_model.get_representative_docs(topic_id)[:3]
        }
        results["topics"].append(topic_data)
    
    # Add document assignments
    for i, (filepath, topic_id, prob) in enumerate(zip(filepaths, topics, probs)):
        doc_data = {
            "path": filepath,
            "title": metadata[i]["title"],
            "primary_topic": topic_id,
            "confidence": float(max(prob)) if hasattr(prob, '__iter__') else float(prob),
            "topics": []
        }
        
        # Multi-label assignment
        if hasattr(prob, '__iter__') and len(prob) > 0:
            # Get top N topics above threshold
            topic_probs = [(j, p) for j, p in enumerate(prob) if p >= config.min_similarity]
            topic_probs.sort(key=lambda x: -x[1])
            
            for topic_idx, topic_prob in topic_probs[:config.max_topics_per_doc]:
                doc_data["topics"].append({
                    "id": topic_idx,
                    "name": topic_names.get(topic_idx, (f"Topic {topic_idx}", ""))[0],
                    "confidence": float(topic_prob)
                })
        
        results["documents"].append(doc_data)
    
    # Save results
    results_path = output_dir / "topic_results.json"
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved results to {results_path}")
    
    # Save topic index as markdown
    index_path = output_dir / "topic_index.md"
    with open(index_path, 'w', encoding='utf-8') as f:
        f.write("# Índice de Temas Descubiertos\n\n")
        f.write(f"*Generado: {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n\n")
        f.write(f"**Documentos analizados:** {len(texts)}\n")
        f.write(f"**Temas descubiertos:** {len(results['topics'])}\n\n")
        f.write("---\n\n")
        
        for topic in results["topics"]:
            f.write(f"## {topic['id']}. {topic['name']}\n\n")
            if topic['description']:
                f.write(f"*{topic['description']}*\n\n")
            f.write(f"**Documentos:** {topic['count']}\n\n")
            f.write(f"**Palabras clave:** {', '.join(topic['keywords'][:7])}\n\n")
            f.write("---\n\n")
    
    logger.info(f"Saved topic index to {index_path}")
    
    # CSV format for spreadsheet analysis
    csv_path = output_dir / "document_topics.csv"
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write("path,title,primary_topic_id,primary_topic_name,primary_confidence,all_topics\n")
        for doc in results["documents"]:
            primary_topic_name = "Outlier"
            if doc["primary_topic"] != -1:
                matching_topic = next((t for t in results["topics"] if t["id"] == doc["primary_topic"]), None)
                if matching_topic:
                    primary_topic_name = matching_topic["name"]
            
            # Format all topics as semicolon-separated list
            all_topics_str = "; ".join([
                f"{t['name']} ({t['confidence']:.2f})"
                for t in doc.get("topics", [])
            ]) if doc.get("topics") else ""
            
            # Escape quotes in CSV
            path_esc = doc["path"].replace('"', '""')
            title_esc = doc["title"].replace('"', '""')
            topic_esc = primary_topic_name.replace('"', '""')
            all_esc = all_topics_str.replace('"', '""')
            
            f.write(f'"{path_esc}","{title_esc}",{doc["primary_topic"]},"{topic_esc}",{doc["confidence"]:.3f},"{all_esc}"\n')
    
    logger.info(f"Saved document listing (CSV) to {csv_path}")
    
    # Markdown format for human reading
    md_path = output_dir / "document_topics.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("# Listado de Documentos y Temas Asignados\n\n")
        f.write(f"*Generado: {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n\n")
        
        # Group by topic
        docs_by_topic = {}
        for doc in results["documents"]:
            topic_id = doc["primary_topic"]
            if topic_id not in docs_by_topic:
                docs_by_topic[topic_id] = []
            docs_by_topic[topic_id].append(doc)
        
        # Sort topics
        sorted_topics = sorted(docs_by_topic.keys())
        
        for topic_id in sorted_topics:
            # Get topic name
            if topic_id == -1:
                topic_name = "Outliers (sin tema claro)"
            else:
                matching_topic = next((t for t in results["topics"] if t["id"] == topic_id), None)
                topic_name = matching_topic["name"] if matching_topic else f"Topic {topic_id}"
            
            docs = docs_by_topic[topic_id]
            f.write(f"## {topic_id}. {topic_name} ({len(docs)} documentos)\n\n")
            
            # Table header
            f.write("| Documento | Confianza | Temas Adicionales |\n")
            f.write("|-----------|-----------|-------------------|\n")
            
            # Sort by confidence descending
            docs_sorted = sorted(docs, key=lambda x: -x["confidence"])
            
            for doc in docs_sorted:
                additional = ", ".join([
                    f"{t['name']} ({t['confidence']:.2f})"
                    for t in doc.get("topics", [])
                    if t["id"] != topic_id  # Don't repeat primary topic
                ]) if doc.get("topics") else "-"
                
                f.write(f"| `{doc['path']}` | {doc['confidence']:.2f} | {additional} |\n")
            
            f.write("\n")
        
    logger.info(f"Saved document listing (Markdown) to {md_path}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Discover topics in Obsidian vault notes",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--config", "-c",
        type=str,
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--vault", "-v",
        type=str,
        help="Path to Obsidian vault (overrides config)"
    )
    parser.add_argument(
        "--max-topics", "-n",
        type=int,
        help="Maximum number of topics (overrides config)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output directory (overrides config)"
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM topic naming"
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        help="Sentence transformer model for embeddings"
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        help="OpenRouter model for topic naming"
    )
    
    args = parser.parse_args()
    
    # Load config
    if args.config:
        config = TopicDiscoveryConfig.from_yaml(args.config)
    else:
        config = TopicDiscoveryConfig()
    
    # Apply CLI overrides
    if args.vault:
        config.vault_path = args.vault
    if args.max_topics:
        config.max_topics = args.max_topics
    if args.output:
        config.output_directory = args.output
    if args.no_llm:
        config.llm_enabled = False
    if args.embedding_model:
        config.embedding_model = args.embedding_model
    if args.llm_model:
        config.llm_model = args.llm_model
    
    # Validate
    if not config.vault_path:
        parser.error("Vault path is required. Use --vault or specify in config file.")
    
    # Run pipeline
    logger.info("=" * 60)
    logger.info("TOPIC DISCOVERY PIPELINE")
    logger.info("=" * 60)
    logger.info(f"Vault: {config.vault_path}")
    logger.info(f"Embedding model: {config.embedding_model}")
    logger.info(f"Max topics: {config.max_topics}")
    logger.info(f"LLM enabled: {config.llm_enabled}")
    if config.seed_topics:
        logger.info(f"Seed topics: {len(config.seed_topics)}")
    logger.info("=" * 60)
    
    results = run_topic_discovery(config)
    
    logger.info("=" * 60)
    logger.info("COMPLETE")
    logger.info(f"Discovered {len(results['topics'])} topics")
    logger.info(f"Results saved to: {config.output_directory}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()