"""
Report Parser for Benchmark Experiments
Parses report files (FREQ and MASS formats) to extract top-k features by layer.
"""

import re
from typing import Dict, List, Tuple, Optional
from pathlib import Path


def parse_report(
    report_path: str,
    top_k: int = 20,
    feature_type: str = "added",
    layer_selection: Optional[List[int]] = None
) -> Dict[int, Dict[str, List[Tuple[int, float]]]]:
    """
    Parse a report file and extract top-k features per layer.
    
    Args:
        report_path: Path to the report file
        top_k: Number of top features to extract per layer
        feature_type: "added", "removed", or "both"
        layer_selection: List of layer indices to include (None = all layers)
    
    Returns:
        Dictionary mapping layer_idx to {
            "added": [(feat_id, score), ...],
            "removed": [(feat_id, score), ...]
        }
    """
    if not Path(report_path).exists():
        raise FileNotFoundError(f"Report file not found: {report_path}")
    
    result = {}
    current_layer = None
    current_section = None  # "added" or "removed"
    
    with open(report_path, 'r') as f:
        for line in f:
            line = line.strip()
            
            # Match layer header: "### LAYER 0 (Avg over 40 pairs)"
            layer_match = re.search(r"### LAYER (\d+)", line)
            if layer_match:
                current_layer = int(layer_match.group(1))
                if layer_selection is None or current_layer in layer_selection:
                    if current_layer not in result:
                        result[current_layer] = {"added": [], "removed": []}
                else:
                    current_layer = None
                current_section = None
                continue
            
            # Match section header: "[+] Added Features (Target):" or "[-] Removed Features (Source):"
            if "[+] Added Features" in line or "[+] New Concept" in line:
                current_section = "added"
                continue
            elif "[-] Removed Features" in line or "[-] Removed Concept" in line:
                current_section = "removed"
                continue
            
            # Match feature line: "Feat 15275 | Score: 0.07606"
            if current_layer is not None and current_section:
                feat_match = re.search(r"Feat\s+(\d+)\s+\|\s+Score:\s+([0-9\.]+)", line)        
                if feat_match:
                    feat_id = int(feat_match.group(1))
                    score = float(feat_match.group(2))
                    
                    # Only add if we want this feature type
                    if feature_type == "both" or feature_type == current_section:
                        result[current_layer][current_section].append((feat_id, score))
    
    # Sort by score (descending) and take top-k for each layer
    for layer_idx in result:
        for section in ["added", "removed"]:
            result[layer_idx][section].sort(key=lambda x: x[1], reverse=True)
            result[layer_idx][section] = result[layer_idx][section][:top_k]
    
    return result


def get_top_features_for_layer(
    parsed_report: Dict[int, Dict[str, List[Tuple[int, float]]]],
    layer_idx: int,
    top_k: int,
    feature_type: str = "added"
) -> List[Tuple[int, float]]:
    """
    Get top-k features for a specific layer.
    
    Args:
        parsed_report: Output from parse_report()
        layer_idx: Layer index
        top_k: Number of top features
        feature_type: "added", "removed", or "both"
    
    Returns:
        List of (feat_id, score) tuples
    """
    if layer_idx not in parsed_report:
        return []
    
    features = []
    if feature_type == "both":
        features.extend(parsed_report[layer_idx]["added"][:top_k])
        features.extend(parsed_report[layer_idx]["removed"][:top_k])
        # Sort by score and take top-k overall
        features.sort(key=lambda x: x[1], reverse=True)
        return features[:top_k]
    else:
        return parsed_report[layer_idx].get(feature_type, [])[:top_k]


def find_report_file(
    report_dir: str,
    concept_diff: str,
    report_type: str = "FREQ"
) -> Optional[str]:
    """
    Find a report file matching the concept diff and report type.
    
    Args:
        report_dir: Directory containing report files
        concept_diff: Concept difference string (e.g., "person_to_firefighter")
        report_type: "FREQ" or "MASS"
    
    Returns:
        Path to report file or None if not found
    """
    report_dir = Path(report_dir)
    
    # Try exact match first
    pattern = f"report_{concept_diff}_{report_type}.txt"
    report_path = report_dir / pattern
    if report_path.exists():
        return str(report_path)
    
    # Try with underscores replaced by spaces or vice versa
    variations = [
        concept_diff,
        concept_diff.replace("_", " "),
        concept_diff.replace(" ", "_"),
    ]
    
    for var in variations:
        pattern = f"report_{var}_{report_type}.txt"
        report_path = report_dir / pattern
        if report_path.exists():
            return str(report_path)
    
    # List available files for debugging
    available = list(report_dir.glob(f"report_*_{report_type}.txt"))
    print(f"[WARNING] Report not found for '{concept_diff}' ({report_type}). Available files:")
    for f in available[:5]:  # Show first 5
        print(f"  - {f.name}")
    
    return None

