#!/usr/bin/env python3
"""
Obsidian Vault Statistics Analyzer
===================================
Analiza un vault de Obsidian para generar estadísticas que permitan
estimar el coste y tiempo del pipeline de topic discovery.

Uso:
    python obsidian_stats.py /ruta/a/tu/vault

Requisitos:
    pip install tiktoken
"""

import os
import sys
import json
import re
from pathlib import Path
from collections import defaultdict
from datetime import datetime

# Intentar importar tiktoken, dar instrucciones si no está
try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    print("AVISO: tiktoken no instalado. Ejecuta: pip install tiktoken")
    print("Se usará estimación aproximada de tokens (palabras × 1.3)")


def count_tokens(text: str, encoding=None) -> int:
    """Cuenta tokens usando tiktoken o estimación."""
    if TIKTOKEN_AVAILABLE and encoding:
        return len(encoding.encode(text))
    else:
        # Estimación: ~1.3 tokens por palabra en texto mixto ES/EN
        words = len(text.split())
        return int(words * 1.3)


def extract_text_from_markdown(content: str) -> str:
    """Extrae texto limpio de markdown, removiendo código y YAML frontmatter."""
    # Remover YAML frontmatter
    content = re.sub(r'^---\n.*?\n---\n', '', content, flags=re.DOTALL)
    
    # Remover bloques de código
    content = re.sub(r'```.*?```', '', content, flags=re.DOTALL)
    content = re.sub(r'`[^`]+`', '', content)
    
    # Remover links de imágenes
    content = re.sub(r'!\[\[.*?\]\]', '', content)
    content = re.sub(r'!\[.*?\]\(.*?\)', '', content)
    
    # Convertir links internos [[nota]] a texto
    content = re.sub(r'\[\[([^\]|]+)(\|[^\]]+)?\]\]', r'\1', content)
    
    # Remover links externos pero mantener texto
    content = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', content)
    
    # Remover headers markdown pero mantener texto
    content = re.sub(r'^#{1,6}\s+', '', content, flags=re.MULTILINE)
    
    # Remover énfasis
    content = re.sub(r'\*\*([^*]+)\*\*', r'\1', content)
    content = re.sub(r'\*([^*]+)\*', r'\1', content)
    content = re.sub(r'__([^_]+)__', r'\1', content)
    content = re.sub(r'_([^_]+)_', r'\1', content)
    
    return content.strip()


def detect_language_simple(text: str) -> str:
    """Detección simple de idioma basada en palabras comunes."""
    spanish_words = {'el', 'la', 'de', 'que', 'y', 'en', 'un', 'una', 'es', 'por', 
                     'con', 'para', 'como', 'más', 'este', 'ya', 'todo', 'pero',
                     'esta', 'ser', 'tiene', 'también', 'fue', 'había', 'muy'}
    english_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                     'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
                     'could', 'should', 'may', 'might', 'must', 'shall', 'can'}
    
    words = set(text.lower().split())
    es_count = len(words & spanish_words)
    en_count = len(words & english_words)
    
    if es_count > en_count:
        return 'es'
    elif en_count > es_count:
        return 'en'
    else:
        return 'unknown'


def analyze_vault(vault_path: str) -> dict:
    """Analiza el vault completo y genera estadísticas."""
    vault = Path(vault_path)
    
    if not vault.exists():
        raise ValueError(f"El vault no existe: {vault_path}")
    
    # Inicializar tiktoken si está disponible
    encoding = None
    if TIKTOKEN_AVAILABLE:
        encoding = tiktoken.get_encoding("cl100k_base")  # Encoding de GPT-4/Claude
    
    stats = {
        "vault_path": str(vault.absolute()),
        "analysis_date": datetime.now().isoformat(),
        "notes": {
            "total": 0,
            "by_extension": defaultdict(int),
            "by_language": defaultdict(int),
            "by_folder": defaultdict(int),
        },
        "content": {
            "total_chars": 0,
            "total_words": 0,
            "total_tokens": 0,
            "chars_per_note": [],
            "words_per_note": [],
            "tokens_per_note": [],
        },
        "structure": {
            "notes_with_links": 0,
            "notes_with_tags": 0,
            "notes_with_frontmatter": 0,
            "total_internal_links": 0,
            "total_tags": 0,
            "unique_tags": set(),
        },
        "files_analyzed": [],
    }
    
    # Buscar todos los archivos markdown
    md_files = list(vault.rglob("*.md"))
    
    for md_file in md_files:
        # Ignorar carpetas ocultas y .obsidian
        if any(part.startswith('.') for part in md_file.parts):
            continue
        
        try:
            content = md_file.read_text(encoding='utf-8')
        except Exception as e:
            print(f"Error leyendo {md_file}: {e}")
            continue
        
        # Estadísticas básicas
        stats["notes"]["total"] += 1
        stats["notes"]["by_extension"][md_file.suffix] += 1
        
        # Carpeta relativa
        relative_folder = str(md_file.parent.relative_to(vault))
        if relative_folder == '.':
            relative_folder = '(raíz)'
        stats["notes"]["by_folder"][relative_folder] += 1
        
        # Extraer texto limpio
        clean_text = extract_text_from_markdown(content)
        
        # Contar caracteres, palabras, tokens
        chars = len(clean_text)
        words = len(clean_text.split())
        tokens = count_tokens(clean_text, encoding)
        
        stats["content"]["total_chars"] += chars
        stats["content"]["total_words"] += words
        stats["content"]["total_tokens"] += tokens
        stats["content"]["chars_per_note"].append(chars)
        stats["content"]["words_per_note"].append(words)
        stats["content"]["tokens_per_note"].append(tokens)
        
        # Detectar idioma
        lang = detect_language_simple(clean_text)
        stats["notes"]["by_language"][lang] += 1
        
        # Analizar estructura
        # Links internos [[...]]
        internal_links = re.findall(r'\[\[([^\]]+)\]\]', content)
        if internal_links:
            stats["structure"]["notes_with_links"] += 1
            stats["structure"]["total_internal_links"] += len(internal_links)
        
        # Tags #tag
        tags = re.findall(r'(?<!\S)#([a-zA-Z0-9_\-/]+)', content)
        if tags:
            stats["structure"]["notes_with_tags"] += 1
            stats["structure"]["total_tags"] += len(tags)
            stats["structure"]["unique_tags"].update(tags)
        
        # Frontmatter YAML
        if content.startswith('---'):
            stats["structure"]["notes_with_frontmatter"] += 1
        
        # Guardar info del archivo
        stats["files_analyzed"].append({
            "path": str(md_file.relative_to(vault)),
            "chars": chars,
            "words": words,
            "tokens": tokens,
            "language": lang,
            "has_links": bool(internal_links),
            "has_tags": bool(tags),
        })
    
    # Convertir set a lista para JSON
    stats["structure"]["unique_tags"] = sorted(stats["structure"]["unique_tags"])
    
    # Calcular estadísticas agregadas
    if stats["content"]["tokens_per_note"]:
        tokens_list = stats["content"]["tokens_per_note"]
        stats["content"]["stats"] = {
            "min_tokens": min(tokens_list),
            "max_tokens": max(tokens_list),
            "avg_tokens": sum(tokens_list) / len(tokens_list),
            "median_tokens": sorted(tokens_list)[len(tokens_list) // 2],
            "p90_tokens": sorted(tokens_list)[int(len(tokens_list) * 0.9)],
            "p99_tokens": sorted(tokens_list)[int(len(tokens_list) * 0.99)] if len(tokens_list) >= 100 else max(tokens_list),
        }
    
    return stats


def estimate_costs(stats: dict, max_topics: int = 10) -> dict:
    """Estima costes de tiempo y dinero basado en las estadísticas."""
    
    total_notes = stats["notes"]["total"]
    total_tokens = stats["content"]["total_tokens"]
    
    estimates = {
        "parameters": {
            "max_topics": max_topics,
            "total_notes": total_notes,
            "total_tokens": total_tokens,
        },
        "embedding": {},
        "clustering": {},
        "naming": {},
        "total": {},
    }
    
    # === EMBEDDINGS ===
    # RTX 3090: ~300-500 notas/segundo con sentence-transformers (batch)
    # Modelo multilingüe: paraphrase-multilingual-MiniLM-L12-v2
    notes_per_second = 350  # Conservador
    embedding_time_seconds = total_notes / notes_per_second
    
    estimates["embedding"] = {
        "model": "paraphrase-multilingual-MiniLM-L12-v2",
        "estimated_time_seconds": round(embedding_time_seconds, 1),
        "estimated_time_human": format_time(embedding_time_seconds),
        "notes_per_second": notes_per_second,
        "cost_usd": 0.0,  # Local, gratis
    }
    
    # === CLUSTERING (UMAP + HDBSCAN) ===
    # UMAP: O(n^1.14) aproximadamente, muy rápido para <100k puntos
    # En RTX 3090 con cuml (GPU): ~1-5 segundos para 10k notas
    # En CPU: ~10-30 segundos para 10k notas
    if total_notes < 1000:
        clustering_time = 2
    elif total_notes < 10000:
        clustering_time = 10
    elif total_notes < 50000:
        clustering_time = 60
    else:
        clustering_time = 180
    
    estimates["clustering"] = {
        "algorithm": "UMAP + HDBSCAN",
        "estimated_time_seconds": clustering_time,
        "estimated_time_human": format_time(clustering_time),
        "cost_usd": 0.0,  # Local, gratis
    }
    
    # === NOMBRADO DE TEMAS (LLM) ===
    # Por cada tema: ~5 documentos representativos × ~200 tokens = 1000 tokens input
    # Output: ~50 tokens (nombre + descripción)
    # Total por tema: ~1050 tokens
    tokens_per_topic = 1050
    total_naming_tokens = max_topics * tokens_per_topic
    
    # Precios OpenRouter (aproximados, Enero 2026)
    # Modelos económicos recomendados:
    openrouter_models = {
        "mistral-7b-instruct": {"input": 0.06, "output": 0.06},  # por millón
        "llama-3.1-8b-instruct": {"input": 0.06, "output": 0.06},
        "gemma-2-9b-it": {"input": 0.08, "output": 0.08},
        "claude-3-haiku": {"input": 0.25, "output": 1.25},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    }
    
    naming_costs = {}
    for model, prices in openrouter_models.items():
        input_cost = (total_naming_tokens * 0.95 / 1_000_000) * prices["input"]
        output_cost = (total_naming_tokens * 0.05 / 1_000_000) * prices["output"]
        naming_costs[model] = round(input_cost + output_cost, 4)
    
    estimates["naming"] = {
        "tokens_per_topic": tokens_per_topic,
        "total_tokens": total_naming_tokens,
        "calls_to_llm": max_topics,
        "estimated_time_seconds": max_topics * 2,  # ~2s por llamada
        "estimated_time_human": format_time(max_topics * 2),
        "cost_by_model_usd": naming_costs,
        "recommended_model": "mistral-7b-instruct",
    }
    
    # === TOTAL ===
    total_time = embedding_time_seconds + clustering_time + (max_topics * 2)
    total_cost = naming_costs["mistral-7b-instruct"]  # Modelo más barato
    
    estimates["total"] = {
        "estimated_time_seconds": round(total_time, 1),
        "estimated_time_human": format_time(total_time),
        "estimated_cost_usd_min": round(total_cost, 4),
        "estimated_cost_usd_max": round(naming_costs["gpt-4o-mini"], 4),
    }
    
    return estimates


def format_time(seconds: float) -> str:
    """Formatea segundos en formato legible."""
    if seconds < 60:
        return f"{seconds:.1f} segundos"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f} minutos"
    else:
        hours = seconds / 3600
        return f"{hours:.1f} horas"


def print_report(stats: dict, estimates: dict):
    """Imprime un reporte legible."""
    print("\n" + "=" * 70)
    print("ANÁLISIS DE VAULT DE OBSIDIAN")
    print("=" * 70)
    
    print(f"\n📁 Vault: {stats['vault_path']}")
    print(f"📅 Fecha: {stats['analysis_date']}")
    
    print("\n" + "-" * 70)
    print("ESTADÍSTICAS DE NOTAS")
    print("-" * 70)
    print(f"Total de notas:         {stats['notes']['total']:,}")
    print(f"Total de caracteres:    {stats['content']['total_chars']:,}")
    print(f"Total de palabras:      {stats['content']['total_words']:,}")
    print(f"Total de tokens:        {stats['content']['total_tokens']:,}")
    
    if "stats" in stats["content"]:
        s = stats["content"]["stats"]
        print(f"\nTokens por nota:")
        print(f"  Mínimo:    {s['min_tokens']:,}")
        print(f"  Máximo:    {s['max_tokens']:,}")
        print(f"  Promedio:  {s['avg_tokens']:.0f}")
        print(f"  Mediana:   {s['median_tokens']:,}")
        print(f"  P90:       {s['p90_tokens']:,}")
    
    print(f"\nDistribución por idioma:")
    for lang, count in sorted(stats['notes']['by_language'].items()):
        pct = count / stats['notes']['total'] * 100
        lang_name = {'es': 'Español', 'en': 'Inglés', 'unknown': 'Desconocido'}.get(lang, lang)
        print(f"  {lang_name}: {count:,} ({pct:.1f}%)")
    
    print(f"\nEstructura:")
    print(f"  Notas con links internos:  {stats['structure']['notes_with_links']:,}")
    print(f"  Notas con tags:            {stats['structure']['notes_with_tags']:,}")
    print(f"  Notas con frontmatter:     {stats['structure']['notes_with_frontmatter']:,}")
    print(f"  Tags únicos existentes:    {len(stats['structure']['unique_tags']):,}")
    
    print("\n" + "-" * 70)
    print("ESTIMACIONES DE COSTE Y TIEMPO")
    print("-" * 70)
    
    print(f"\n🔢 Embeddings ({estimates['embedding']['model']}):")
    print(f"   Tiempo estimado: {estimates['embedding']['estimated_time_human']}")
    print(f"   Coste: GRATIS (local en RTX 3090)")
    
    print(f"\n🔀 Clustering (UMAP + HDBSCAN):")
    print(f"   Tiempo estimado: {estimates['clustering']['estimated_time_human']}")
    print(f"   Coste: GRATIS (local)")
    
    print(f"\n🏷️ Nombrado de temas (LLM vía OpenRouter):")
    print(f"   Llamadas al LLM: {estimates['naming']['calls_to_llm']}")
    print(f"   Tokens totales:  ~{estimates['naming']['total_tokens']:,}")
    print(f"   Tiempo estimado: {estimates['naming']['estimated_time_human']}")
    print(f"   Coste por modelo:")
    for model, cost in estimates['naming']['cost_by_model_usd'].items():
        print(f"     {model}: ${cost:.4f}")
    
    print("\n" + "-" * 70)
    print("RESUMEN TOTAL")
    print("-" * 70)
    print(f"⏱️  Tiempo total estimado: {estimates['total']['estimated_time_human']}")
    print(f"💰 Coste total estimado:  ${estimates['total']['estimated_cost_usd_min']:.4f} - ${estimates['total']['estimated_cost_usd_max']:.4f}")
    
    print("\n" + "=" * 70)


def main():
    if len(sys.argv) < 2:
        print("Uso: python obsidian_stats.py /ruta/a/tu/vault [max_topics]")
        print("\nEjemplo:")
        print("  python obsidian_stats.py ~/Documents/MyVault")
        print("  python obsidian_stats.py ~/Documents/MyVault 15")
        sys.exit(1)
    
    vault_path = sys.argv[1]
    max_topics = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    
    print(f"Analizando vault: {vault_path}")
    print(f"Máximo de temas configurado: {max_topics}")
    print("Esto puede tardar unos segundos...")
    
    # Analizar vault
    stats = analyze_vault(vault_path)
    
    # Estimar costes
    estimates = estimate_costs(stats, max_topics)
    
    # Imprimir reporte
    print_report(stats, estimates)
    
    # Guardar JSON completo
    output_file = "obsidian_vault_stats.json"
    
    # Preparar datos para JSON (remover listas grandes para legibilidad)
    json_output = {
        "vault_path": stats["vault_path"],
        "analysis_date": stats["analysis_date"],
        "notes": dict(stats["notes"]),
        "content": {
            "total_chars": stats["content"]["total_chars"],
            "total_words": stats["content"]["total_words"],
            "total_tokens": stats["content"]["total_tokens"],
            "stats": stats["content"].get("stats", {}),
        },
        "structure": {
            k: v if not isinstance(v, set) else list(v) 
            for k, v in stats["structure"].items()
        },
        "estimates": estimates,
    }
    
    # Convertir defaultdicts a dicts normales
    json_output["notes"]["by_extension"] = dict(json_output["notes"]["by_extension"])
    json_output["notes"]["by_language"] = dict(json_output["notes"]["by_language"])
    json_output["notes"]["by_folder"] = dict(json_output["notes"]["by_folder"])
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(json_output, f, indent=2, ensure_ascii=False)
    
    print(f"\n📄 Estadísticas completas guardadas en: {output_file}")
    print("   Comparte este fichero para ajustar las estimaciones.")


if __name__ == "__main__":
    main()