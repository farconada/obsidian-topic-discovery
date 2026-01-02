# Guía Rápida - Cómo Usar el Topic Discovery

## Lo que tienes

Un pipeline completo de topic discovery validado y funcional que incluye:

- ✅ Script principal (`topic_discovery.py`)
- ✅ Archivo de configuración de ejemplo (`config.yaml`)
- ✅ Script de datos de prueba (`create_test_data.py`)
- ✅ Archivo de requisitos (`requirements.txt`)
- ✅ Documentación completa (`README.md`)

## Cómo ejecutarlo en tu PC con RTX 3090

### Paso 1: Instalar uv (solo la primera vez)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Reinicia tu terminal después de instalar.

### Paso 2: Configurar el entorno

```bash
# En el directorio topic_discovery/
cd topic_discovery

# Crear entorno virtual con Python 3.11
uv venv --python 3.11

# Activar entorno
source .venv/bin/activate

# Instalar dependencias
uv pip install -r requirements.txt
```

### Paso 3: Configurar para tu vault

```bash
# Copiar configuración de ejemplo
cp config.yaml mi_vault_config.yaml
```

Edita `mi_vault_config.yaml` con tu editor favorito:

```yaml
vault:
  path: "/ruta/a/tu/vault/obsidian"  # <-- Cambiar esto

embedding:
  model: "intfloat/multilingual-e5-large"  # Modelo de alta calidad
  device: "cuda"  # Usará tu RTX 3090
  batch_size: 32

topics:
  max_topics: 10  # Ajustar según necesites
  max_topics_per_doc: 3

# Temas que conoces (opcional pero recomendado)
seed_topics:
  - ["python", "programación", "código", "desarrollo"]
  - ["investigación", "papers", "estudios", "ciencia"]
  - ["productividad", "GTD", "organización", "hábitos"]
  # Añade más temas que sepas que tienes...

llm:
  enabled: true
  api_key: "${OPENROUTER_API_KEY}"
  model: "anthropic/claude-3-haiku"  # ~$0.003 para 10 temas
```

### Paso 4: Obtener API key de OpenRouter

1. Ve a https://openrouter.ai/
2. Regístrate/inicia sesión
3. Ve a Keys y crea una nueva API key
4. Exporta la key:

```bash
export OPENROUTER_API_KEY="sk-or-v1-..."
```

### Paso 5: Ejecutar

```bash
python topic_discovery.py --config mi_vault_config.yaml
```

## Qué esperar

Para tu vault de ~3000 notas:

```
=============================================================
TOPIC DISCOVERY PIPELINE
=============================================================
Vault: /tu/vault
Embedding model: intfloat/multilingual-e5-large
Max topics: 10
LLM enabled: True
=============================================================
Loading documents...
Found 2974 markdown files
Loaded 2974 documents after filtering
Loading embedding model: intfloat/multilingual-e5-large
Using device: cuda
Generating embeddings for 2974 documents...
Batches: 100% |████████| 93/93 [00:25<00:00]  # ~30 segundos en RTX 3090
Saved embeddings to output/embeddings.npy
Embeddings shape: (2974, 1024)
Building BERTopic model...
Fitting topic model...
BERTopic - Dimensionality - Completed ✓          # ~5 segundos
BERTopic - Cluster - Completed ✓                # ~2 segundos
BERTopic - Representation - Completed ✓
Discovered 9 topics (excluding outliers)
Generating LLM names for 9 topics...
Naming topics: 100% |████████| 9/9 [00:18<00:00]  # ~20 segundos
Generating visualizations...
  - Saved intertopic distance map
  - Saved topic hierarchy
  - Saved topic barchart
  - Saved document clusters
  - Saved topic similarity heatmap
Saved model to output/bertopic_model
Saved results to output/topic_results.json
Saved topic index to output/topic_index.md
=============================================================
COMPLETE
Discovered 9 topics
Results saved to: ./output
=============================================================
```

**Tiempo total**: ~1-2 minutos  
**Coste**: < \$0.01

## Ver los resultados

```bash
# Resumen legible
cat output/topic_index.md

# Visualizaciones (abrir en navegador)
open output/visualizations/intertopic_distance_map.html
open output/visualizations/topic_barchart.html

# Datos completos
cat output/topic_results.json
```

## Ejecutar de nuevo

Si quieres ajustar parámetros y re-ejecutar:

```bash
# Borrar resultados previos
rm -rf output

# Ajustar parámetros en mi_vault_config.yaml
# Ejecutar de nuevo
python topic_discovery.py --config mi_vault_config.yaml
```

Los embeddings se cachean, así que la segunda ejecución será mucho más rápida (solo clustering y nombrado).

## Siguientes pasos

Una vez obtengas buenos resultados, puedes:

1. Exportar los temas a tags de Obsidian (futura feature)
2. Ajustar los seed topics basándote en lo descubierto
3. Re-ejecutar con más o menos temas (`max_topics`)
4. Experimentar con diferentes modelos de embeddings

---

**¿Problemas?** Consulta el README.md completo o abre un issue.