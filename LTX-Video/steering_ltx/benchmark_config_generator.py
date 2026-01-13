"""
Config Generator for Benchmark Experiments
Generates YAML steering configs from parsed report features.
"""

import yaml
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from datetime import datetime
try:
    from .benchmark_report_parser import parse_report, get_top_features_for_layer
except ImportError:
    from benchmark_report_parser import parse_report, get_top_features_for_layer


def generate_config(
    report_path: str,
    top_k: int,
    strength: float,
    sae_base_path: str,
    feature_type: str = "added",
    layer_selection: Optional[List[int]] = None,
    mode: str = "add",
    apply_cond: bool = True,
    apply_uncond: bool = False,
    active_steps: str = "all",
    use_relative_strength: bool = True
) -> Dict:
    """
    Generate a steering config YAML structure from report features.
    
    Args:
        report_path: Path to the report file
        top_k: Number of top features to use per layer
        strength: Strength multiplier (if use_relative_strength=True) or fixed strength (if False)
        sae_base_path: Base path for SAE checkpoints
        feature_type: "added", "removed", or "both"
        layer_selection: List of layer indices to use (None = all layers)
        mode: Steering mode ("add" or "scale")
        apply_cond: Apply to conditional stream
        apply_uncond: Apply to unconditional stream
        active_steps: Which steps to apply ("all" or list of step indices)
        use_relative_strength: If True, strength is a multiplier: final = score * strength.
                              If False, strength is applied uniformly to all features.
    
    Returns:
        Dictionary representing the YAML config structure
    """
    # Parse the report
    parsed_report = parse_report(
        report_path=report_path,
        top_k=top_k,
        feature_type=feature_type,
        layer_selection=layer_selection
    )
    
    if not parsed_report:
        raise ValueError(f"No features found in report: {report_path}")
    
    # Build config structure with metadata
    config = {
        "sae_base_path": sae_base_path,
        "metadata": {
            "report_path": report_path,
            "top_k": top_k,
            "strength_multiplier": strength,
            "use_relative_strength": use_relative_strength,
            "feature_type": feature_type,
            "num_layers": len(parsed_report),
            "generated_at": datetime.now().isoformat() if hasattr(datetime, 'now') else None
        },
        "defaults": {
            "mode": mode,
            "apply_cond": apply_cond,
            "apply_uncond": apply_uncond
        },
        "interventions": []
    }
    
    # Create intervention for each layer
    for layer_idx in sorted(parsed_report.keys()):
        # Get features separately for added and removed to handle signs correctly
        added_features = parsed_report[layer_idx].get("added", [])[:top_k]
        removed_features = parsed_report[layer_idx].get("removed", [])[:top_k]
        
        # Combine features based on feature_type
        if feature_type == "both":
            # Combine and sort by absolute score
            all_features = []
            for feat_id, score in added_features:
                all_features.append(("added", feat_id, score))
            for feat_id, score in removed_features:
                all_features.append(("removed", feat_id, score))
            # Sort by score (descending) and take top-k
            all_features.sort(key=lambda x: x[2], reverse=True)
            all_features = all_features[:top_k]
        elif feature_type == "added":
            all_features = [("added", feat_id, score) for feat_id, score in added_features]
        elif feature_type == "removed":
            all_features = [("removed", feat_id, score) for feat_id, score in removed_features]
        else:
            all_features = []
        
        if not all_features:
            continue
        
        # Map layer index to group index
        # Reports use LAYER 0-11, groups are 0-indexed (preserve exact mapping)
        # LAYER 0 -> group_idx 0, LAYER 1 -> group_idx 1, etc.
        group_idx = layer_idx
        
        # Calculate final strengths and build feature configs with metadata
        feature_configs = []
        for section, feat_id, original_score in all_features:
            if use_relative_strength:
                # Relative steering: final_strength = original_score * strength_multiplier
                # For "added" features: positive (add the feature)
                # For "removed" features: negative (remove/suppress the feature)
                if section == "added":
                    final_strength = original_score * strength
                else:  # removed
                    final_strength = -original_score * strength
            else:
                # Fixed strength: use the same strength for all features
                # For "removed" features, make it negative
                if section == "added":
                    final_strength = strength
                else:  # removed
                    final_strength = -strength
            
            # Build informative feature entry with metadata
            feature_entry = {
                "id": feat_id,
                "strength": final_strength,
                # Metadata for logging/debugging
                "original_score": original_score,
                "feature_type": section,  # "added" or "removed"
                "strength_multiplier": strength if use_relative_strength else None,
                "calculation": f"{original_score} × {strength} = {final_strength:.6f}" if use_relative_strength else f"fixed = {final_strength:.6f}"
            }
            feature_configs.append(feature_entry)
        
        intervention = {
            "group_idx": group_idx,
            "layer_idx": layer_idx,  # Include original layer index for reference
            "active_steps": active_steps,
            "num_features": len(feature_configs),
            "top_k": top_k,
            "features": feature_configs
        }
        
        config["interventions"].append(intervention)
    
    return config


def save_config(config: Dict, output_path: str):
    """
    Save config dictionary to YAML file.
    
    Args:
        config: Config dictionary
        output_path: Path to save YAML file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def generate_config_for_experiment(
    report_path: str,
    top_k: int,
    strength: float,
    output_dir: str,
    sae_base_path: str,
    feature_type: str = "added",
    layer_selection: Optional[List[int]] = None,
    use_relative_strength: bool = True,
    **kwargs
) -> str:
    """
    Generate and save a config file for a specific experiment.
    
    Args:
        report_path: Path to the report file
        top_k: Number of top features
        strength: Strength multiplier (if use_relative_strength=True) or fixed strength (if False)
        output_dir: Directory to save config
        sae_base_path: Base path for SAE checkpoints
        feature_type: "added", "removed", or "both"
        layer_selection: List of layer indices (None = all)
        use_relative_strength: If True, strength is a multiplier: final = score * strength.
                              If False, strength is applied uniformly to all features.
        **kwargs: Additional config parameters
    
    Returns:
        Path to saved config file
    """
    config = generate_config(
        report_path=report_path,
        top_k=top_k,
        strength=strength,
        sae_base_path=sae_base_path,
        feature_type=feature_type,
        layer_selection=layer_selection,
        use_relative_strength=use_relative_strength,
        **kwargs
    )
    
    # Generate filename
    strength_label = "mult" if use_relative_strength else "fixed"
    config_filename = f"config_top{top_k}_strength{strength:.1f}_{strength_label}.yaml"
    config_path = Path(output_dir) / config_filename
    
    save_config(config, str(config_path))
    
    return str(config_path)

