#!/usr/bin/env python3
"""
Generate synthetic test data for the topic discovery pipeline.
Creates a mock Obsidian vault with documents across known topics.
"""

import os
import random
from pathlib import Path

# Predefined topics with representative text snippets (Spanish)
TOPICS = {
    "programacion_python": [
        """# Funciones en Python
Las funciones son bloques de código reutilizables. Se definen con `def`:
```python
def saludar(nombre):
    return f"Hola, {nombre}"
```
Las funciones pueden tener parámetros por defecto y argumentos variables.""",

        """# Clases y objetos
La programación orientada a objetos en Python usa clases:
```python
class Persona:
    def __init__(self, nombre):
        self.nombre = nombre
```
Los objetos son instancias de clases con atributos y métodos.""",

        """# Decoradores Python
Los decoradores modifican el comportamiento de funciones:
```python
@staticmethod
def metodo_estatico():
    pass
```
Son muy útiles para logging, caching y validación.""",

        """# List comprehensions
Las comprensiones de lista son una forma elegante de crear listas:
```python
cuadrados = [x**2 for x in range(10)]
```
También existen dict comprehensions y set comprehensions.""",
    ],
    
    "machine_learning": [
        """# Redes neuronales
Las redes neuronales son modelos de aprendizaje profundo inspirados en el cerebro.
Consisten en capas de neuronas conectadas que aprenden patrones en los datos.
El entrenamiento usa backpropagation para ajustar los pesos.""",

        """# Regresión lineal
La regresión lineal modela la relación entre variables:
y = mx + b
Se minimiza el error cuadrático medio para encontrar los mejores parámetros.
Es la base de muchos algoritmos más complejos.""",

        """# Validación cruzada
La validación cruzada evalúa modelos de ML de forma robusta.
K-fold divide los datos en K partes y entrena K veces.
Evita el sobreajuste y da una estimación más fiable del rendimiento.""",

        """# Transformers y atención
Los transformers revolucionaron el NLP con el mecanismo de atención.
Self-attention permite relacionar todas las posiciones de una secuencia.
BERT, GPT y otros modelos usan esta arquitectura.""",
    ],
    
    "productividad": [
        """# GTD: Getting Things Done
GTD es un sistema de productividad de David Allen.
Los pasos son: capturar, clarificar, organizar, reflexionar, actuar.
La bandeja de entrada debe vaciarse regularmente.""",

        """# Técnica Pomodoro
La técnica Pomodoro divide el trabajo en intervalos de 25 minutos.
Cada intervalo es un "pomodoro" seguido de un descanso de 5 minutos.
Después de 4 pomodoros, se toma un descanso largo de 15-30 minutos.""",

        """# Hábitos atómicos
Los pequeños cambios producen resultados extraordinarios.
El sistema de hábitos se basa en: señal, rutina, recompensa.
Apilar hábitos nuevos sobre existentes facilita su adopción.""",

        """# Gestión del tiempo
La matriz de Eisenhower clasifica tareas por urgencia e importancia.
Urgente+importante: hacer ahora. Importante+no urgente: planificar.
Urgente+no importante: delegar. Ni urgente ni importante: eliminar.""",
    ],
    
    "finanzas_personales": [
        """# Presupuesto 50/30/20
La regla 50/30/20 divide los ingresos:
- 50% necesidades (vivienda, comida, transporte)
- 30% deseos (ocio, hobbies)
- 20% ahorro e inversión""",

        """# Fondo de emergencia
El fondo de emergencia cubre 3-6 meses de gastos.
Debe estar en cuenta de fácil acceso y bajo riesgo.
Es la primera meta de ahorro antes de invertir.""",

        """# Interés compuesto
El interés compuesto es la octava maravilla del mundo.
A = P(1 + r/n)^(nt)
Empezar a invertir joven aprovecha el tiempo a tu favor.""",

        """# Diversificación
No poner todos los huevos en la misma cesta.
Combinar acciones, bonos, inmobiliario reduce el riesgo.
Los ETFs facilitan la diversificación automática.""",
    ],
    
    "salud_bienestar": [
        """# Sueño de calidad
Dormir 7-9 horas es esencial para la salud.
La higiene del sueño incluye horarios regulares y evitar pantallas.
El sueño profundo y REM tienen funciones diferentes.""",

        """# Nutrición equilibrada
Una dieta equilibrada incluye todos los macronutrientes.
Proteínas, carbohidratos y grasas en proporciones adecuadas.
Los micronutrientes (vitaminas, minerales) también son esenciales.""",

        """# Ejercicio físico
30 minutos de ejercicio moderado al día mejoran la salud.
Combinar cardio y fuerza es ideal.
El ejercicio reduce el estrés y mejora el estado de ánimo.""",

        """# Meditación mindfulness
La meditación reduce el estrés y mejora la concentración.
Empezar con 5-10 minutos al día es suficiente.
Apps como Headspace o Calm pueden ayudar a comenzar.""",
    ],
}


def generate_test_vault(output_path: str, notes_per_topic: int = 10, add_noise: bool = True):
    """Generate a test vault with synthetic notes."""
    vault = Path(output_path)
    vault.mkdir(parents=True, exist_ok=True)
    
    # Create .obsidian folder (to be ignored)
    (vault / ".obsidian").mkdir(exist_ok=True)
    (vault / ".obsidian" / "config.json").write_text("{}")
    
    note_count = 0
    
    for topic_name, content_samples in TOPICS.items():
        # Create topic folder
        topic_folder = vault / topic_name.replace("_", " ").title()
        topic_folder.mkdir(exist_ok=True)
        
        for i in range(notes_per_topic):
            # Select base content
            base_content = random.choice(content_samples)
            
            # Add some variation
            if add_noise:
                # Add random links
                links = []
                if random.random() > 0.5:
                    other_topic = random.choice(list(TOPICS.keys()))
                    links.append(f"[[{other_topic.replace('_', ' ').title()}]]")
                
                # Add random tags
                tags = []
                if random.random() > 0.7:
                    tags.append(f"#{topic_name.split('_')[0]}")
                
                # Compose note
                content = base_content
                if links:
                    content += f"\n\nRelacionado: {', '.join(links)}"
                if tags:
                    content += f"\n\nTags: {' '.join(tags)}"
            else:
                content = base_content
            
            # Add frontmatter sometimes
            if random.random() > 0.5:
                frontmatter = f"""---
created: 2024-01-{random.randint(1,28):02d}
tags: [{topic_name.split('_')[0]}]
---

"""
                content = frontmatter + content
            
            # Save note
            note_name = f"nota_{topic_name}_{i+1:02d}.md"
            note_path = topic_folder / note_name
            note_path.write_text(content, encoding='utf-8')
            note_count += 1
    
    # Add some mixed/ambiguous notes
    mixed_folder = vault / "Misceláneo"
    mixed_folder.mkdir(exist_ok=True)
    
    for i in range(5):
        # Combine content from two topics
        topic1, topic2 = random.sample(list(TOPICS.keys()), 2)
        content1 = random.choice(TOPICS[topic1])[:200]
        content2 = random.choice(TOPICS[topic2])[:200]
        
        mixed_content = f"""# Nota mixta {i+1}

{content1}

---

{content2}
"""
        note_path = mixed_folder / f"mixta_{i+1:02d}.md"
        note_path.write_text(mixed_content, encoding='utf-8')
        note_count += 1
    
    print(f"Created test vault with {note_count} notes at: {vault}")
    print(f"Topics: {list(TOPICS.keys())}")
    return str(vault)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate test data for topic discovery")
    parser.add_argument("--output", "-o", default="./test_vault", help="Output path for test vault")
    parser.add_argument("--notes-per-topic", "-n", type=int, default=10, help="Notes per topic")
    parser.add_argument("--no-noise", action="store_true", help="Don't add random variations")
    
    args = parser.parse_args()
    
    generate_test_vault(
        output_path=args.output,
        notes_per_topic=args.notes_per_topic,
        add_noise=not args.no_noise
    )


if __name__ == "__main__":
    main()