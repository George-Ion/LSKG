# LSKG: Board Game Knowledge Graph for Clinical and Hobbyist Recommendations

This project builds and enriches a Board Game Knowledge Graph (LSKG) from BoardGameGeek-derived data, then uses semantic and structural methods to map game mechanics to cognitive tasks and therapeutic goals.

The repository supports two main use cases:
- Clinical or therapeutic analysis with explainable evidence trails.
- Hobbyist discovery and practical game recommendations.

## Repository Contents

Core files:
- `LSKG copy 2.ipynb`: Main end-to-end notebook (schema, ingestion, enrichment, inference, validation, queries).
- `build_mechanic_to_task_mapping.py`: Script to (re)build mechanic-to-task mappings using sentence embeddings.
- `boardgame_kg_bg.ttl`: Exported schema graph.
- `boardgame_kg_data.ttl`: Populated and enriched data graph.
- `mechanic_to_task.json`: Mechanic-to-task mapping output.
- `mechanic_to_task_scores.json`: Mapping scores per mechanic/task.
- `inferred_mappings_sbert_struct.json`: Hybrid inference output for silent mechanics.
- `clinical_audit_trail.csv`: Explainability-oriented audit trail export.
- `rdf2vec_live_cache.npz`: Cached RDF2Vec vectors for faster structural inference.
- `LSKG Project Report.pdf`: Final report for the project.

Data folder:
- `Board_games/boardgame-geek-dataset_organized.csv`: Main structured board game dataset.
- `Board_games/boardgamegeek.json`: Additional raw/source game metadata.

## Method Overview

1. Define RDF schema for board games, mechanics, cognitive tasks, goals, and constraints.
2. Load and clean board game data from CSV.
3. Construct RDF triples for entities and relations.
4. Map mechanics to cognitive tasks using sentence embeddings (S-BERT).
5. Add therapeutic goals and user constraints derived from mapped tasks.
6. Reify `requiresTask` links and attach evidence scores/provenance.
7. Run hybrid link prediction (RDF2Vec + S-BERT) for unassigned mechanics.
8. Validate graph quality with SHACL constraints.
9. Run clinical and hobbyist SPARQL query packs.
10. Export transparent clinical audit artifacts.

## Setup

Recommended Python version: 3.10+

Create and activate a virtual environment, then install dependencies used in the notebook.

Example package set:
- `rdflib`
- `pandas`
- `numpy`
- `requests`
- `sentence-transformers`
- `pyrdf2vec`
- `pyshacl`
- `scikit-learn`

The notebook contains commented `%pip install ...` commands in the first cells for convenience.

## How To Run

1. Open `LSKG copy 2.ipynb`.
2. Execute cells in order from top to bottom.
3. If needed, set `REBUILD_MECHANIC_TASK = True` in the mapping section to regenerate mapping artifacts.
4. Optionally switch RDF2Vec profile (`fast` or `final`) in the hybrid inference section.
5. Re-run serialization/export cells to refresh `*.ttl`, `*.json`, and `clinical_audit_trail.csv` outputs.

## Outputs and Explainability

The project emphasizes traceability:
- Reified statements (`rdf:Statement`) are used for `requiresTask` links.
- `lskg:semanticSimilarityScore` stores evidence strengths.
- `lskg:sourceResearch` stores model/literature provenance.
- `clinical_audit_trail.csv` consolidates mapping evidence and citations for reporting.

## Notes

- This repo intentionally excludes local environments and caches via `.gitignore` (including `.venv` and `__pycache__`).
- Large generated artifacts are currently versioned because they are part of the project deliverables.
