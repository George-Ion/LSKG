import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.request import urlopen

import pandas as pd
from sentence_transformers import SentenceTransformer, util

# Declare cognitive domains with clinical definitions and functional requirements.
CLINICAL_DEFINITIONS: Dict[str, Dict[str, str]] = {
    "Working Memory": {
        "clinical_definition": "Working Memory: tracking, matching, remembering, managing, recalling, collecting.",
        "functional_requirements": "track information, remember sequences, maintain and manipulate game state.",
    },
    "Cognitive Flexibility": {
        "clinical_definition": "Cognitive Flexibility: adapting, switching, shifting, sorting, adjusting, reacting.",
        "functional_requirements": "switch strategies, adjust to changing rules, react to new states.",
    },
    "Fluid Intelligence": {
        "clinical_definition": "Fluid Intelligence: recognizing, deducing, solving, strategizing, reasoning, decoding.",
        "functional_requirements": "identify patterns, solve abstract problems, reason through novel situations.",
    },
    "Theory of Mind": {
        "clinical_definition": "Theory of Mind: bluffing, predicting, deceiving, concealing, observing, roleplaying.",
        "functional_requirements": "infer intentions, predict opponents, detect deception and hidden roles.",
    },
    "Social Communication": {
        "clinical_definition": "Social Communication: trading, negotiating, collaborating, cooperating, communicating, interacting.",
        "functional_requirements": "structured interaction, teamwork, communication around shared game goals.",
    },
    "Visuospatial Processing": {
        "clinical_definition": "Visuospatial Processing: rotating, placing, navigating, moving, positioning, searching.",
        "functional_requirements": "track spatial relationships, navigate grids, manipulate object positions.",
    },
    "Executive Planning": {
        "clinical_definition": "Executive Planning: queuing, programming, allocating, sequencing, anticipating, organizing.",
        "functional_requirements": "plan ahead, sequence actions, allocate resources, anticipate future turns.",
    },
}

# Adding lexical prior knowledge for each domain to improve matching of short mechanic labels.
DOMAIN_KEYWORDS: Dict[str, List[str]] = {
    "Working Memory": ["memory", "recall", "sequence", "track", "retain", "remember","match"],
    "Cognitive Flexibility": ["switch", "adapt", "shift", "change", "flexible", "adjust"],
    "Fluid Intelligence": ["pattern", "deduce", "solve", "reason", "logic", "abstract"],
    "Theory of Mind": ["bluff", "deceive", "predict", "hidden", "role", "infer", "intention"],
    "Social Communication": ["social", "cooperate", "team", "trade", "negotiate", "communicate", "auction", "bid"],
    "Visuospatial Processing": ["spatial", "grid", "tile", "move", "position", "route", "map"],
    "Executive Planning": ["plan", "queue", "sequence", "allocate", "resource", "program", "strategy"],
}

COG_ATLAS_ENDPOINTS: Tuple[str, str] = (
    "https://www.cognitiveatlas.org/api/v-alpha/task",
    "https://www.cognitiveatlas.org/api/v-alpha/concept",
)

# Synonym hints for expanding mechanic tokens during lexical matching. 
# This is only used for lexical scoring, not embedding expansion, to avoid noise.
TOKEN_SYNONYMS: Dict[str, List[str]] = {
    "auction": ["bid", "bidding", "trade", "market", "negotiation", "social"],
    "bidding": ["bid", "auction", "trade", "market", "negotiation"],
    "drafting": ["draft", "select", "choice", "plan", "strategy"],
    "queue": ["sequence", "plan", "order"],
    "worker": ["resource", "allocation", "plan"],
    "movement": ["move", "spatial", "position", "grid", "map"],
    "hidden": ["deception", "infer", "theory", "mind"],
}

# Direct alias hints for common mechanics that may not be well captured by token-level expansion.
MECHANIC_ALIAS_HINTS: Dict[str, str] = {
    "memory": "working memory short-term recall remember sequence",
    "negotiation": "social communication persuasion theory of mind interaction",
    "trading": "social exchange negotiation communication cooperation",
    "bluffing": "deception hidden information theory of mind prediction",
    "hidden roles": "deception inference social deduction theory of mind",
    "social deduction": "inference deception hidden information perspective taking",
    "push your luck": "risk uncertainty impulse inhibition decision under uncertainty",
    "dice rolling": "probability randomness chance uncertainty risk assessment",
    "auction bidding": "valuation probability decision making social interaction",
    "auction / bidding": "valuation probability decision making social interaction",
    "worker placement": "planning sequencing allocation executive function",
    "action queue": "planning sequencing executive control delayed execution",
    "action drafting": "planning selection prioritization executive planning",
    "set collection": "memory categorization pattern recognition",
    "pattern recognition": "pattern detection fluid intelligence abstract reasoning",
    "grid movement": "visuospatial navigation positioning spatial planning",
    "tile placement": "visuospatial planning positioning pattern building",
    "route network building": "planning graph search spatial reasoning",
    "route/network building": "planning graph search spatial reasoning",
    "real-time": "time pressure inhibition cognitive flexibility sustained attention",
    "simultaneous action selection": "processing speed planning inhibition decision making",
    "cooperative game": "teamwork communication collaboration Social Communication",
    "variable player powers": "flexible adaptation switching roles changing abilities",
    "variable phase order": "adapting to change shifting sequences cognitive flexibility",
    "modular board": "changing environment spatial adaptation shifting layout",
    "scenario / mission / campaign game": "changing rules adapting to new objectives flexibility",
    "player elimination": "emotional regulation coping with loss frustration tolerance",
    "take that": "managing conflict emotional stress frustration tolerance regulation",
    "king of the hill": "competitive stress persisting through conflict regulation",
    "sudden death ending": "managing anxiety high pressure emotional control",
    "tug of war": "persisting through setbacks managing stress regulation",
}

# Lowercasing and removing punctuation for more robust token matching
def normalize_text(text: str) -> List[str]:
    return "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in text).split()

# Basic stemming by removing common suffixes to improve lexical matching of mechanic tokens to domain keywords.
def normalize_token(token: str) -> str:
    t = token.lower().strip()
    for suffix in ("ing", "ed", "es", "s"):
        if len(t) > 4 and t.endswith(suffix):
            t = t[: -len(suffix)]
            break
    return t

# Expand mechanic tokens with synonyms for more robust lexical overlap scoring.
def expand_tokens(tokens: List[str]) -> List[str]:
    expanded: List[str] = []
    for token in tokens:
        base = normalize_token(token)
        expanded.append(base)
        for syn in TOKEN_SYNONYMS.get(base, []):
            expanded.append(normalize_token(syn))
    # Keep order deterministic and unique while preserving original tokens.
    return list(dict.fromkeys(expanded))

# Compute a lexical overlap score between a mechanic name and a domain name based on token overlap with domain keywords. 
# This is used as a complementary signal to embedding similarity, especially for short mechanic labels that may not embeded
def lexical_overlap_score(mechanic_name: str, domain_name: str, domain_keywords: Dict[str, List[str]]) -> float:
    mech_tokens = expand_tokens(normalize_text(mechanic_name))
    # Comparison with expanded doamain keywords to improve recall of lexical matches.
    domain_tokens = [normalize_token(t) for t in domain_keywords.get(domain_name, [])]
    domain_set = set(domain_tokens)
    if not mech_tokens or not domain_set:
        return 0.0

    hits = sum(1 for tok in mech_tokens if tok in domain_set)
    # Normalize by domain size to keep score in [0,1] and comparable across domains.
    return hits / float(len(domain_set))

# Expanding mechanic text with synonyms and related concepts to improve embedding similarity.
def expand_mechanic_text(mechanic_name: str) -> str:
    norm_tokens = normalize_text(mechanic_name)
    norm_name = " ".join(norm_tokens)

    expansions: List[str] = [mechanic_name, norm_name]

    # Direct alias lookup.
    if norm_name in MECHANIC_ALIAS_HINTS:
        expansions.append(MECHANIC_ALIAS_HINTS[norm_name])

    # Token-based expansion using synonyms.
    token_set = set(norm_tokens)
    if "memory" in token_set:
        expansions.append("working memory recall retention sequence")
    if "hidden" in token_set:
        expansions.append("inference uncertainty theory of mind")
    if "draft" in token_set or "drafting" in token_set:
        expansions.append("selection prioritization planning")
    if "queue" in token_set:
        expansions.append("action sequencing delayed planning")
    if "dice" in token_set or "random" in token_set:
        expansions.append("probability randomness uncertainty")
    if "negotiation" in token_set or "trading" in token_set:
        expansions.append("social communication cooperation persuasion")
    if "movement" in token_set or "grid" in token_set or "tile" in token_set:
        expansions.append("visuospatial navigation positioning spatial planning")
    if "worker" in token_set or "placement" in token_set:
        expansions.append("resource allocation planning executive planning")
    if "real" in token_set and "time" in token_set:
        expansions.append("time pressure inhibition sustained attention")

    # Deduplicate while preserving order.
    seen = set()
    unique_parts = []
    for part in expansions:
        cleaned = " ".join(part.split())
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            unique_parts.append(cleaned)

    return " ; ".join(unique_parts)


def enrich_domain_keywords_with_cognitive_atlas(
    domain_keywords: Dict[str, List[str]], timeout: int = 12
) -> Dict[str, List[str]]:
    """Augment domain keyword lists from Cognitive Atlas task/concept catalogs."""
    enriched = {k: list(v) for k, v in domain_keywords.items()}
    rows: List[dict] = []

    for url in COG_ATLAS_ENDPOINTS:
        try:
            with urlopen(url, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status != 200:
                    continue
                payload = json.loads(resp.read().decode("utf-8"))
            if not isinstance(payload, list):
                continue
            rows.extend(payload)
        except Exception:
            continue

    if not rows:
        print("Cognitive Atlas enrichment skipped: catalog unavailable")
        return enriched

    hits = 0
    for domain_name in enriched:
        norm_domain = " ".join(normalize_text(domain_name))
        terms = set()
        for row in rows:
            name_val = str(row.get("name", ""))
            alias_val = row.get("alias", [])
            alias_chunks = alias_val if isinstance(alias_val, list) else [alias_val]
            row_text = " ".join([name_val] + [str(x) for x in alias_chunks]).lower()
            if norm_domain not in row_text:
                continue
            for chunk in [name_val] + alias_chunks:
                for tok in normalize_text(str(chunk)):
                    if len(tok) >= 4:
                        terms.add(normalize_token(tok))

        if terms:
            base = set(normalize_token(t) for t in enriched[domain_name])
            merged = list(base.union(terms))
            enriched[domain_name] = sorted(merged)
            hits += 1

    print(f"Cognitive Atlas keyword enrichment hits: {hits}/{len(enriched)}")
    return enriched

# Read mechanics from CSV, split by separator, and return a unique sorted list of mechanic names.
def read_unique_mechanics(csv_path: Path, mechanic_column: str = "mechanics", sep: str = ";") -> List[str]:
    df = pd.read_csv(csv_path)
    if mechanic_column not in df.columns:
        raise ValueError(f"Column '{mechanic_column}' not found in {csv_path}.")

    mechanics = set()
    # Split mechanics by separator and strip whitespace, ignoring empty entries.
    for raw in df[mechanic_column].dropna().astype(str):
        for token in raw.split(sep):
            item = token.strip()
            if item:
                mechanics.add(item)

    return sorted(mechanics)

# Combining each domain clinical definition and functional requirements into a one string for embedding 
# to capture both clinical and functional aspects of the domain in a single representation.
def domain_text(domain_payload: Dict[str, str]) -> str:
    definition = domain_payload.get("clinical_definition", "").strip()
    requirements = domain_payload.get("functional_requirements", "").strip()
    return f"Clinical definition: {definition} Functional requirements: {requirements}".strip()

# Core mapping function that matches the list of mechanics to the clinical domains.
def map_mechanics_to_domains(
    clinical_definitions: Dict[str, Dict[str, str]],
    mechanic_list: List[str],
    threshold: float = 0.65,
    # The model that is going to be used for embedding the mechanics and domain texts.
    model_name: str = "all-MiniLM-L6-v2",
    max_domains_per_mechanic: Optional[int] = None,
    fallback_threshold: Optional[float] = None,
    force_top1: bool = False,
    use_expansion: bool = True,
    # Weight for embedding score in the final hybrid score.
    embedding_weight: float = 0.85,
    # Relaxed hybrid threshold used when lexical overlap is strong.
    lexical_relax_threshold: float = 0.30,
    # Overlap threshold for lexical score to trigger relaxed hybrid threshold.
    lexical_relax_min_overlap: float = 0.50,
    domain_keywords: Optional[Dict[str, List[str]]] = None,
) -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, float]], Dict[str, Dict[str, Dict[str, float]]]]:
    """
    Map each mechanic to domain(s) with cosine similarity >= threshold.

    Returns:
    - mapping: {'MechanicName': ['Domain1', 'Domain2']}
    - score_table: {'MechanicName': {'Domain1': 0.81, ...}}  # hybrid score
    - score_breakdown: {'MechanicName': {'Domain1': {'hybrid': 0.81, 'embedding': 0.75, 'lexical': 0.14}}}
    """
    domains = list(clinical_definitions.keys())
    domain_corpus = [domain_text(clinical_definitions[d]) for d in domains]
    effective_domain_keywords = domain_keywords if domain_keywords is not None else DOMAIN_KEYWORDS

    model = SentenceTransformer(model_name)
    emb_dim = model.get_sentence_embedding_dimension()
    if emb_dim != 384:
        raise RuntimeError(
            f"Expected 384-dimensional embeddings for {model_name}, got {emb_dim}."
        )

    domain_embeddings = model.encode(domain_corpus, convert_to_tensor=True, normalize_embeddings=True)
    mechanic_corpus = [expand_mechanic_text(m) if use_expansion else m for m in mechanic_list]
    mechanic_embeddings = model.encode(mechanic_corpus, convert_to_tensor=True, normalize_embeddings=True)

    sim_matrix = util.cos_sim(mechanic_embeddings, domain_embeddings)

    mapping: Dict[str, List[str]] = {}
    score_table: Dict[str, Dict[str, float]] = {}
    score_breakdown: Dict[str, Dict[str, Dict[str, float]]] = {}

    lexical_weight = 1.0 - embedding_weight
    if embedding_weight < 0.0 or embedding_weight > 1.0:
        raise ValueError("embedding_weight must be between 0.0 and 1.0")
    if lexical_relax_threshold < 0.0 or lexical_relax_threshold > 1.0:
        raise ValueError("lexical_relax_threshold must be between 0.0 and 1.0")
    if lexical_relax_min_overlap < 0.0 or lexical_relax_min_overlap > 1.0:
        raise ValueError("lexical_relax_min_overlap must be between 0.0 and 1.0")

    for mech_idx, mechanic in enumerate(mechanic_list):
        passing_scores = []
        all_scores = []
        score_by_domain: Dict[str, float] = {}
        breakdown_by_domain: Dict[str, Dict[str, float]] = {}

        for dom_idx, domain in enumerate(domains):
            embed_score = float(sim_matrix[mech_idx, dom_idx].item())
            lexical_score = lexical_overlap_score(mechanic, domain, effective_domain_keywords)
            hybrid_score = (embedding_weight * embed_score) + (lexical_weight * lexical_score)

            embed_rounded = round(embed_score, 4)
            lexical_rounded = round(lexical_score, 4)
            hybrid_rounded = round(hybrid_score, 4)

            score_by_domain[domain] = hybrid_rounded
            breakdown_by_domain[domain] = {
                "hybrid": hybrid_rounded,
                "embedding": embed_rounded,
                "lexical": lexical_rounded,
            }

            all_scores.append((domain, hybrid_rounded))
            lexical_gate = lexical_rounded >= lexical_relax_min_overlap
            relaxed_pass = lexical_gate and hybrid_rounded >= lexical_relax_threshold
            strict_pass = hybrid_rounded >= threshold

            if strict_pass or relaxed_pass:
                passing_scores.append((domain, hybrid_rounded))

        passing_scores.sort(key=lambda x: x[1], reverse=True)
        all_scores.sort(key=lambda x: x[1], reverse=True)

        selected_scores = passing_scores
        if not selected_scores and fallback_threshold is not None and all_scores:
            top_domain, top_score = all_scores[0]
            if top_score >= fallback_threshold:
                selected_scores = [(top_domain, top_score)]

        if not selected_scores and force_top1 and all_scores:
            top_domain, top_score = all_scores[0]
            selected_scores = [(top_domain, top_score)]

        if max_domains_per_mechanic is not None:
            selected_scores = selected_scores[:max_domains_per_mechanic]

        mapping[mechanic] = [domain for domain, _ in selected_scores]
        score_table[mechanic] = score_by_domain
        score_breakdown[mechanic] = breakdown_by_domain

    return mapping, score_table, score_breakdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Map board game mechanics to clinical cognitive domains.")
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("Board_games") / "boardgame-geek-dataset_organized.csv",
        help="Path to CSV containing the mechanics column.",
    )
    parser.add_argument(
        "--mechanics-file",
        type=Path,
        default=None,
        help="Optional JSON file containing a prebuilt mechanic list (list of strings).",
    )
    parser.add_argument("--mechanic-column", type=str, default="mechanics", help="Mechanics column name in CSV.")
    parser.add_argument("--sep", type=str, default=";", help="Separator used in mechanics column.")
    parser.add_argument("--threshold", type=float, default=0.40, help="Cosine similarity threshold tau.")
    parser.add_argument(
        "--fallback-threshold",
        type=float,
        default=0.25,
        help="If no domain passes --threshold, assign top-1 only when top score >= fallback threshold.",
    )
    parser.add_argument(
        "--force-top1",
        action="store_true",
        help="Always assign top-1 when no domain passes thresholds.",
    )
    parser.add_argument(
        "--max-domains",
        type=int,
        default=2,
        help="Optional cap on number of matched domains per mechanic.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("mechanic_to_task.json"),
        help="Output mapping JSON path.",
    )
    parser.add_argument(
        "--output-scores",
        type=Path,
        default=Path("mechanic_to_task_scores.json"),
        help="Output full per-domain score table JSON path.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="all-MiniLM-L6-v2",
        help="Sentence-Transformers model.",
    )
    parser.add_argument(
        "--embedding-weight",
        type=float,
        default=0.85,
        help="Weight for embedding score in hybrid scoring. Lexical weight is (1 - embedding-weight).",
    )
    parser.add_argument(
        "--lexical-relax-threshold",
        type=float,
        default=0.10,
        help="Relaxed hybrid threshold used when lexical overlap is strong.",
    )
    parser.add_argument(
        "--lexical-relax-min-overlap",
        type=float,
        default=0.50,
        help="Minimum lexical overlap required before relaxed threshold is applied.",
    )
    parser.add_argument(
        "--no-expansion",
        action="store_true",
        help="Disable alias/rule-based mechanic text expansion before embedding.",
    )
    parser.add_argument(
        "--output-breakdown",
        type=Path,
        default=None,
        help="Optional output score breakdown (hybrid/embedding/lexical) JSON path.",
    )
    parser.add_argument(
        "--no-atlas-enrichment",
        action="store_true",
        help="Disable Cognitive Atlas catalog-based domain keyword enrichment.",
    )

    args = parser.parse_args()

    if args.mechanics_file:
        mechanic_list = json.loads(args.mechanics_file.read_text(encoding="utf-8"))
        if not isinstance(mechanic_list, list):
            raise ValueError("--mechanics-file must contain a JSON list of mechanic strings.")
    else:
        mechanic_list = read_unique_mechanics(args.csv_path, args.mechanic_column, args.sep)

    effective_domain_keywords = DOMAIN_KEYWORDS
    if not args.no_atlas_enrichment:
        effective_domain_keywords = enrich_domain_keywords_with_cognitive_atlas(DOMAIN_KEYWORDS)

    mapping, score_table, score_breakdown = map_mechanics_to_domains(
        clinical_definitions=CLINICAL_DEFINITIONS,
        mechanic_list=mechanic_list,
        threshold=args.threshold,
        model_name=args.model_name,
        max_domains_per_mechanic=args.max_domains,
        fallback_threshold=args.fallback_threshold,
        force_top1=args.force_top1,
        use_expansion=not args.no_expansion,
        embedding_weight=args.embedding_weight,
        lexical_relax_threshold=args.lexical_relax_threshold,
        lexical_relax_min_overlap=args.lexical_relax_min_overlap,
        domain_keywords=effective_domain_keywords,
    )

    args.output.write_text(json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
    args.output_scores.write_text(json.dumps(score_table, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.output_breakdown is not None:
        args.output_breakdown.write_text(json.dumps(score_breakdown, indent=2, ensure_ascii=False), encoding="utf-8")

    total = len(mechanic_list)
    matched = sum(1 for v in mapping.values() if v)
    print(f"Mechanics processed: {total}")
    print(
        "Mechanics with >=1 assigned domain "
        f"(tau={args.threshold}, fallback={args.fallback_threshold}, force_top1={args.force_top1}): {matched}"
    )
    print(f"Mechanic text expansion enabled: {not args.no_expansion}")
    print(f"Cognitive Atlas keyword enrichment enabled: {not args.no_atlas_enrichment}")
    print(f"Hybrid weights: embedding={args.embedding_weight}, lexical={round(1.0 - args.embedding_weight, 4)}")
    print(
        "Lexical relax gate: "
        f"threshold={args.lexical_relax_threshold}, min_overlap={args.lexical_relax_min_overlap}"
    )
    print(f"Mapping saved to: {args.output}")
    print(f"Score table saved to: {args.output_scores}")
    if args.output_breakdown is not None:
        print(f"Score breakdown saved to: {args.output_breakdown}")


if __name__ == "__main__":
    main()

