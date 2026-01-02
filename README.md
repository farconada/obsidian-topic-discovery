# Topic Discovery for Obsidian

Descubre automáticamente los temas latentes en tu vault de Obsidian usando técnicas modernas de NLP.

## Características

- **Embeddings semánticos**: Usa modelos multilingües de sentence-transformers
- **Clustering automático**: UMAP + HDBSCAN para descubrimiento de clusters
- **Nombrado con LLM**: Nombres descriptivos generados por IA vía OpenRouter
- **Temas semilla**: Guía el descubrimiento con temas conocidos
- **Visualizaciones**: Mapas interactivos de temas con BERTopic
- **Multi-etiqueta**: Cada nota puede pertenecer a múltiples temas

## Requisitos

- Python 3.10+
- GPU NVIDIA con CUDA (recomendado, funciona en CPU pero más lento)
- ~8GB VRAM para modelo `multilingual-e5-large`

## Instalación con uv (Recomendado)

[uv](https://github.com/astral-sh/uv) es un gestor de paquetes Python ultrarrápido que crea entornos aislados para evitar conflictos con librerías del sistema.

### 1. Instalar uv

```bash
# Linux/macOS (método recomendado)
curl -LsSf https://astral.sh/uv/install.sh | sh

# O con pipx
pipx install uv

# O con pip (menos recomendado)
pip install uv
```

Reinicia tu terminal después de instalar.

### 2. Crear entorno y instalar dependencias

```bash
# Navegar al directorio del proyecto
cd topic_discovery

# Crear entorno virtual con Python 3.11
uv venv --python 3.11

# Activar entorno
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows (PowerShell)

# Instalar dependencias
uv pip install -r requirements.txt
```

### 3. Verificar instalación

```bash
python -c "import bertopic; import sentence_transformers; import torch; print(f'PyTorch CUDA: {torch.cuda.is_available()}'); print('OK')"
```

### 4. (Opcional) Instalar con soporte CUDA

Si tienes una GPU NVIDIA y quieres aceleración:

```bash
# Reinstalar PyTorch con CUDA (ajusta la versión según tu CUDA)
uv pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## Uso Rápido

### Opción 1: Con archivo de configuración (Recomendado)

```bash
# Copiar y editar configuración
cp config.yaml mi_config.yaml

# Editar mi_config.yaml con tu ruta de vault y preferencias
# (usa tu editor favorito)

# Configurar API key de OpenRouter (para nombrado de temas)
export OPENROUTER_API_KEY="tu-api-key-aqui"

# Ejecutar
python topic_discovery.py --config mi_config.yaml
```

### Opción 2: Solo argumentos de línea de comandos

```bash
# Sin nombrado LLM (solo c-TF-IDF keywords)
python topic_discovery.py \
  --vault /ruta/a/tu/vault \
  --max-topics 10 \
  --output ./resultados \
  --no-llm

# Con nombrado LLM
export OPENROUTER_API_KEY="tu-api-key"
python topic_discovery.py \
  --vault /ruta/a/tu/vault \
  --max-topics 10 \
  --output ./resultados \
  --llm-model anthropic/claude-3-haiku
```

## Opciones de Línea de Comandos

| Argumento | Descripción |
|-----------|-------------|
| `--config, -c` | Ruta al archivo de configuración YAML |
| `--vault, -v` | Ruta al vault de Obsidian |
| `--max-topics, -n` | Número máximo de temas |
| `--output, -o` | Directorio de salida |
| `--no-llm` | Desactivar nombrado con LLM |
| `--embedding-model` | Modelo de embeddings (ver tabla abajo) |
| `--llm-model` | Modelo de OpenRouter |

## Temas Semilla (Seed Topics)

Puedes guiar el descubrimiento proporcionando temas conocidos en el archivo de configuración:

```yaml
# En config.yaml
seed_topics:
  - ["python", "programación", "código", "función", "clase", "módulo"]
  - ["machine learning", "modelo", "entrenamiento", "red neuronal", "deep learning"]
  - ["productividad", "GTD", "tareas", "organización", "hábitos"]
  - ["finanzas", "inversión", "ahorro", "presupuesto"]
  - ["salud", "ejercicio", "nutrición", "sueño", "bienestar"]

# Modo de uso de seed topics:
# false = Los topics semilla guían pero no limitan (default)
# true = Zero-shot: documentos se clasifican primero en topics semilla
use_zeroshot: false
```

**¿Cómo funcionan los seed topics?**

1. **Modo guiado** (`use_zeroshot: false`): 
   - BERTopic usa las palabras semilla para inicializar los centroides de los clusters
   - Permite que emerjan temas adicionales no previstos
   - Recomendado para descubrimiento exploratorio

2. **Modo zero-shot** (`use_zeroshot: true`):
   - Los documentos se clasifican primero en los temas semilla
   - Solo se crean clusters adicionales para documentos que no encajan
   - Útil cuando tienes una taxonomía definida

## Modelos de Embeddings Recomendados

| Modelo | Dimensiones | Calidad | Velocidad | VRAM |
|--------|-------------|---------|-----------|------|
| `intfloat/multilingual-e5-large` | 1024 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ~4GB |
| `BAAI/bge-m3` | 1024 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ~4GB |
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | 768 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ~2GB |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ~1GB |

**Recomendación para tu setup (RTX 3090, 24GB VRAM)**: Usa `intfloat/multilingual-e5-large` para máxima calidad.

## Modelos LLM de OpenRouter (para nombrado)

| Modelo | Coste (input/output por 1M tokens) | Calidad | Velocidad |
|--------|----------------------------|---------|-----------|
| `mistralai/mistral-7b-instruct` | \$0.06 / \$0.06 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| `meta-llama/llama-3.1-8b-instruct` | \$0.06 / \$0.06 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| `google/gemma-2-9b-it` | \$0.08 / \$0.08 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| `anthropic/claude-3-haiku` | \$0.25 / \$1.25 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| `openai/gpt-4o-mini` | \$0.15 / \$0.60 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |

**Recomendación**: `anthropic/claude-3-haiku` ofrece el mejor balance calidad/precio para nombrado en español.

## Salida

El pipeline genera:

```
output/
├── topic_results.json      # Resultados completos en JSON
├── topic_index.md          # Índice legible en Markdown
├── embeddings.npy          # Embeddings cacheados (reutilizables)
├── bertopic_model/         # Modelo guardado (reutilizable)
└── visualizations/
    ├── intertopic_distance_map.html  # Mapa 2D de distancia entre temas
    ├── topic_hierarchy.html          # Dendrograma jerárquico
    ├── topic_barchart.html           # Palabras clave por tema
    ├── document_clusters.html        # Documentos en espacio 2D
    └── topic_similarity_heatmap.html # Matriz de similitud
```

## Validación con Datos de Prueba

Antes de ejecutar en tu vault real:

```bash
# Generar vault de prueba con 75 notas en 5 temas
python create_test_data.py --output ./test_vault --notes-per-topic 15

# Ejecutar pipeline (sin LLM para prueba rápida)
python topic_discovery.py \
  --vault ./test_vault \
  --max-topics 5 \
  --output ./test_output \
  --no-llm
```

## Estimación de Recursos para tu Vault

Basado en tus estadísticas (~3000 notas, 5.5M tokens, 93% español):

| Fase | Tiempo Estimado | Coste |
|------|-----------------|-------|
| Embeddings (e5-large, RTX 3090) | ~30-60 segundos | Gratis |
| UMAP + HDBSCAN | ~5-10 segundos | Gratis |
| Nombrado LLM (10 temas, Haiku) | ~20 segundos | ~\$0.003 |
| **Total** | **~1-2 minutos** | **< \$0.01** |

## Troubleshooting

### CUDA out of memory

```yaml
# En config.yaml, reduce batch_size
embedding:
  batch_size: 16  # o incluso 8
```

### Pocos temas descubiertos

```yaml
# Reduce min_cluster_size para permitir clusters más pequeños
hdbscan:
  min_cluster_size: 15
  min_samples: 5
```

### Demasiados temas

```yaml
# Aumenta min_cluster_size o reduce max_topics
topics:
  max_topics: 8

hdbscan:
  min_cluster_size: 50
```

### Error "CUDA requested but not available"

El script detecta automáticamente si CUDA está disponible y usa CPU si no. No es un error, solo una advertencia.

### Error al instalar con pip

```bash
# Asegúrate de tener build tools
# Ubuntu/Debian:
sudo apt-get install build-essential python3-dev

# Fedora:
sudo dnf install gcc gcc-c++ python3-devel
```

## Licencia

MIT