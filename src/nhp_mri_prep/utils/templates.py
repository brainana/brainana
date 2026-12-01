"""
Template management utilities for nhp_mri_prep.

This module provides functionality to manage and resolve template specifications
from a predefined pool of templates.
"""

import os
from collections import defaultdict
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from .logger import get_logger

logger = get_logger(__name__)


# Accepted NIfTI extensions for a custom template file.
CUSTOM_TEMPLATE_EXTENSIONS = (".nii", ".nii.gz")


def has_nifti_extension(value: str) -> bool:
    """True if ``value`` ends in an accepted NIfTI extension (``.nii`` / ``.nii.gz``)."""
    return str(value).strip().endswith(CUSTOM_TEMPLATE_EXTENSIONS)


def is_custom_template_path(value: Optional[str]) -> bool:
    """Return True when ``value`` is *intended* as a custom template file path.

    A registered spec looks like ``NMT2Sym`` or ``NMT2Sym:res-05:brain`` — it never
    contains a path separator and never ends in a NIfTI extension. A custom template is
    a filesystem path (contains a separator) or a bare NIfTI filename.

    This is a string-shape check only (no filesystem access). It deliberately returns
    True for a path with a *wrong* extension (e.g. ``/data/tpl.mgz``) so that resolution
    rejects it loudly rather than falling through to registered-spec lookup — see
    ``TemplateManager.resolve_template``.
    """
    if not value:
        return False
    text = str(value).strip()
    if not text:
        return False
    if os.sep in text or (os.altsep and os.altsep in text):
        return True
    return has_nifti_extension(text)


def space_label_for(output_space: Optional[str]) -> str:
    """Resolve the BIDS ``space-<label>`` string for a given ``output_space`` value.

    - Custom template file path -> the literal label ``"template"``.
    - Empty / None -> ``"NMT2Sym"`` (preserves the pipeline's historic fallback).
    - Registered spec (e.g. ``NMT2Sym:res-05:brain``) -> the first ``:``-token.
    """
    if is_custom_template_path(output_space):
        return "template"
    if not output_space:
        return "NMT2Sym"
    return str(output_space).split(":")[0]


def _parse_resolution(res_str: Optional[str]) -> float:
    """Parse resolution string to numeric value for comparison.

    Examples: res-05 -> 0.5, res-025 -> 0.25, res-1 -> 1.0, res-04 -> 0.4
    """
    if not res_str:
        return float("inf")
    res_str = str(res_str).strip().lower()
    if res_str.startswith("res-"):
        try:
            return float(res_str[4:])
        except ValueError:
            pass
    return float("inf")


def _extract_res_from_atlas_path(path: Path) -> Optional[str]:
    """Extract res-* component from atlas filename."""
    name = path.stem
    if name.endswith(".nii"):
        name = name[:-4]
    for part in name.split("_"):
        if part.startswith("res-"):
            return part
    return None


TEMPLATE_CONTRASTS = ("T1w", "T2w")


def _with_contrast(t1w_path: str, contrast: str, template_spec: str) -> str:
    """The ``contrast`` counterpart of a catalogued (T1w) template file."""
    if contrast == "T1w":
        return t1w_path
    if contrast not in TEMPLATE_CONTRASTS:
        raise ValueError(
            f"Unknown template contrast '{contrast}'; expected one of {TEMPLATE_CONTRASTS}"
        )
    path = Path(t1w_path)
    parts = path.name.split("_")
    if "T1w" not in parts:
        raise ValueError(f"Template file has no T1w token: {path.name}")
    parts[parts.index("T1w")] = contrast
    candidate = path.with_name("_".join(parts))
    if not candidate.is_file():
        # template_zoo/template/<Space>/tpl-*: list the space:res this zoo ships for the
        # contrast (head and _brain images share a spec; res-025 ships _brain only).
        shipped = sorted(
            {
                ":".join(f.name.split("_")[:2]).removeprefix("tpl-")
                for pattern in (
                    f"tpl-*_{contrast}.nii.gz",
                    f"tpl-*_{contrast}_brain.nii.gz",
                )
                for f in path.parent.parent.glob(f"*/{pattern}")
            }
        )
        raise ValueError(
            f"No {contrast} template for output space '{template_spec}' "
            f"(expected {candidate.name}). {contrast} templates ship for: "
            f"{', '.join(shipped) or 'none'}."
        )
    return str(candidate)


class TemplateManager:
    """Manages template discovery and resolution."""

    def __init__(self, template_dir: Optional[str] = None):
        """Initialize template manager."""
        self.template_dir = self._get_template_directory(template_dir)
        self._templates = self._discover_templates()

        # Default values for template resolution
        self.defaults = {"template": "NMT2Sym", "res": "res-05", "desc": "brain"}

    def _get_template_directory(self, custom_dir: Optional[str]) -> Path:
        """Get the template directory path."""
        if custom_dir:
            return Path(custom_dir)

        # Templates are always in project_root/template_zoo
        # nhp_mri_prep/utils/templates.py -> nhp_mri_prep -> src -> brainana
        project_root = Path(__file__).parent.parent.parent.parent
        template_dir = project_root / "template_zoo"

        if not template_dir.exists():
            raise FileNotFoundError(f"Template directory not found: {template_dir}")

        logger.debug(f"System: template directory - {template_dir}")
        return template_dir

    def _discover_templates(self) -> Dict[str, Dict[str, str]]:
        """Discover available templates under template_zoo/template/.

        Volume templates live in template_zoo/template/<Space>/ (e.g. NMT2Sym, MEBRAINS).
        Parses: tpl-{name}_res-{resolution}[_{components}]*_T1w[_{desc}].nii.gz
        Returns: Dict mapping template_name -> {spec: file_path}
        """
        template_root = self.template_dir / "template"
        if not template_root.is_dir():
            raise FileNotFoundError(
                f"Template subdirectory not found: {template_root}. "
                "Expected template_zoo/template/ with volume templates."
            )
        templates = defaultdict(dict)

        for template_file in template_root.glob("**/*.nii.gz"):
            parsed = self._parse_template_filename(template_file)
            if parsed:
                template_name, components, spec = parsed
                templates[template_name][spec] = str(template_file)
                # Also store the parsed components for later use
                templates[template_name][f"_components_{spec}"] = components
                logger.debug(
                    f"Data: found template - {template_name} -> {spec} -> {template_file.name}"
                )

        return dict(templates)

    def _parse_template_filename(
        self, template_file: Path
    ) -> Optional[tuple[str, Dict[str, str], str]]:
        """Parse a template filename into components.

        Returns: (template_name, components_dict, spec_string)
        """
        filename = template_file.name

        # Match: tpl-{name}_res-{resolution}[_{other}]*_T1w[_{desc}].nii.gz
        if not filename.startswith("tpl-") or not filename.endswith(".nii.gz"):
            return None

        # Remove tpl- prefix and .nii.gz suffix
        name_part = filename.replace("tpl-", "").replace(".nii.gz", "")

        # Split by underscore
        parts = name_part.split("_")

        # Find T1w position (required)
        if "T1w" not in parts:
            return None

        t1w_idx = parts.index("T1w")

        # Everything before T1w contains template name and components
        # Everything after T1w is description
        before_t1w = parts[:t1w_idx]
        after_t1w = parts[t1w_idx + 1 :]

        if not before_t1w:
            return None

        # First part is template name
        template_name = before_t1w[0]

        # Parse components
        components = {}
        for part in before_t1w[1:]:
            if "-" in part:
                key, value = part.split("-", 1)
                components[key] = f"{key}-{value}"
            else:
                # Handle components without '-' (shouldn't happen normally)
                components[part] = part

        # Add description if present
        if after_t1w:
            components["desc"] = "_".join(after_t1w)

        # Create spec string: template_name:component1:component2:...
        spec_parts = [template_name]

        # Add components in a consistent order
        component_order = ["res", "hemi", "desc"]  # Define preferred order
        for key in component_order:
            if key in components:
                spec_parts.append(components[key])

        # Add any remaining components not in the standard order
        for key, value in sorted(components.items()):
            if key not in component_order:
                spec_parts.append(value)

        spec = ":".join(spec_parts)

        return template_name, components, spec

    def _parse_template_spec(self, template_spec: str) -> tuple[str, Dict[str, str]]:
        """Parse a user-provided template specification into components.

        Args:
            template_spec: User spec like "NMT2Sym:res-1:brain"

        Returns:
            (template_name, components_dict)
        """
        spec_parts = template_spec.split(":")
        if not spec_parts:
            raise ValueError(f"Invalid template spec: '{template_spec}'")

        template_name = spec_parts[0]
        components = {}

        for part in spec_parts[1:]:
            if "-" in part:
                # Handle res-1, hemi-lh, etc.
                key, value = part.split("-", 1)
                components[key] = f"{key}-{value}"
            else:
                # Handle desc components like 'brain', 'brainWoCerebellumBrainstem'
                components["desc"] = part

        return template_name, components

    def list_available_templates(self) -> List[str]:
        """List all available template specifications."""
        all_specs = []
        for template_name, specs in self._templates.items():
            # Filter out internal _components_ entries
            filtered_specs = [
                spec for spec in specs.keys() if not spec.startswith("_components_")
            ]
            all_specs.extend(filtered_specs)
        return sorted(all_specs)

    def list_templates(self) -> Dict[str, List[str]]:
        """List templates grouped by name."""
        result = {}
        for name, specs in self._templates.items():
            # Filter out internal _components_ entries
            filtered_specs = [
                spec for spec in specs.keys() if not spec.startswith("_components_")
            ]
            result[name] = sorted(filtered_specs)
        return result

    def resolve_template(
        self, template_spec: Optional[str] = None, contrast: str = "T1w"
    ) -> str:
        """Resolve template specification to file path.

        ``contrast`` (T1w, T2w) picks the template image of that contrast. Templates are
        catalogued by their T1w files; the T2w one is the same name with ``_T1w`` ->
        ``_T2w``; each shipped T2w template documents its origin in its .json sidecar.
        A missing T2w counterpart is an error, never a fallback to the T1w
        image. A custom template file is returned as given: its contrast is the user's
        responsibility (discovery refuses one for T2w-only subjects).

        Args:
            template_spec: Specification like:
                          "NMT2Sym"
                          "NMT2Sym:res-1"
                          "NMT2Sym:res-1:brain"
                          "NMT2Sym:hemi-lh:res-1:brain"
                          If None, uses default "NMT2Sym:res-05:brain"

        Returns:
            Absolute path to template file

        Raises:
            ValueError: If specification is invalid or not found
        """
        # Use default if none provided
        if template_spec is None:
            template_spec = f"{self.defaults['template']}:{self.defaults['res']}:{self.defaults['desc']}"

        # Custom template: a filesystem path to a NIfTI file. Bypass the spec-lookup
        # machinery entirely and return the resolved absolute path (outputs land in the
        # 'template' space; see space_label_for). Fail loudly (never fall back to spec
        # lookup) when the extension is wrong or the file is missing.
        if is_custom_template_path(template_spec):
            if not has_nifti_extension(template_spec):
                raise ValueError(
                    f"Custom template must be a .nii or .nii.gz file, got: '{template_spec}'"
                )
            custom_path = Path(template_spec)
            if not custom_path.is_file():
                raise ValueError(f"Custom template file not found: '{template_spec}'")
            resolved = str(custom_path.resolve())
            logger.debug(f"System: using custom template file - {resolved}")
            if contrast != "T1w":
                logger.warning(
                    f"Template: custom template {custom_path.name} is used as is for a "
                    f"{contrast} image; its contrast must match ({contrast})"
                )
            return resolved

        logger.debug(f"System: resolving template spec - {template_spec}")

        # Parse the requested specification using the same logic as file parsing
        template_name, requested_components = self._parse_template_spec(template_spec)

        # Check if template name exists
        if template_name not in self._templates:
            available_names = sorted(self._templates.keys())
            raise ValueError(
                f"Template '{template_name}' not found. Available templates: {available_names}"
            )

        # Get all specifications for this template
        available_specs = {
            k: v
            for k, v in self._templates[template_name].items()
            if not k.startswith("_components_")
        }

        # Find best match using component-based scoring algorithm
        best_match = self._find_best_match_by_components(
            template_name, requested_components, available_specs
        )

        if best_match:
            logger.debug(
                f"System: resolved template spec '{template_spec}' to best match '{best_match}'"
            )
            return _with_contrast(available_specs[best_match], contrast, template_spec)

        # If no match found, list available options
        available_specs_list = sorted(available_specs.keys())
        raise ValueError(
            f"No suitable match found for '{template_spec}'. Available options for {template_name}: {available_specs_list}"
        )

    def _find_best_match_by_components(
        self,
        template_name: str,
        requested_components: Dict[str, str],
        available_specs: Dict[str, str],
    ) -> Optional[str]:
        """Find the best matching template specification using component-based logic."""

        valid_candidates = []

        for spec, _ in available_specs.items():
            # Get the stored components for this spec
            components_key = f"_components_{spec}"
            if components_key not in self._templates[template_name]:
                continue

            spec_components = self._templates[template_name][components_key]

            # Check if this candidate meets ALL requested components
            if self._meets_all_requirements(requested_components, spec_components):
                score = self._calculate_component_score(
                    requested_components, spec_components
                )
                valid_candidates.append((score, spec))
                logger.debug(
                    f"Data: valid candidate {spec} - components={spec_components}, score={score}"
                )
            else:
                logger.debug(
                    f"Data: rejected candidate {spec} - missing required components"
                )

        if not valid_candidates:
            return None

        # Sort by score (highest first) and return the best match
        valid_candidates.sort(reverse=True, key=lambda x: x[0])
        return valid_candidates[0][1]

    def _meets_all_requirements(
        self, requested: Dict[str, str], available: Dict[str, str]
    ) -> bool:
        """Check if available components satisfy all requested components."""
        for key, value in requested.items():
            if key not in available or available[key] != value:
                return False
        return True

    def _calculate_component_score(
        self, requested: Dict[str, str], available: Dict[str, str]
    ) -> int:
        """Calculate matching score between requested and available components."""
        score = 0

        # Base score for exact matches (already guaranteed by _meets_all_requirements)
        score += len(requested) * 100

        # Bonus for having default components when not explicitly specified
        # If user didn't specify a resolution, prefer res-05
        if (
            "res" not in requested
            and "res" in available
            and available["res"] == "res-05"
        ):
            score += 20

        # If user didn't specify a description, prefer brain
        if (
            "desc" not in requested
            and "desc" in available
            and available["desc"] == "brain"
        ):
            score += 20

        # Among candidates with same defaults, prefer simpler matches (fewer extra components)
        extra_components = len(available) - len(requested)
        score += max(0, 10 - extra_components)  # Bonus for fewer extra components

        return score

    def discover_atlases(
        self,
        space_name: str,
        template_res: Optional[str] = None,
    ) -> List[Tuple[str, Path]]:
        """Discover atlases in the given template space.

        Searches under template_zoo/atlas/ for files matching
        atlas-*_space-{space_name}_*.nii.gz. Matches by space only, ignoring
        resolution. When multiple resolutions exist for the same atlas, picks
        the one closest to template_res if provided.

        Args:
            space_name: Template space name (e.g. 'NMT2Sym', 'MEBRAINS')
            template_res: Optional resolution spec (e.g. 'res-05', 'res-1')
                         used to pick closest atlas when multiple exist.

        Returns:
            List of (atlas_name, atlas_file_path) tuples.
        """
        atlas_root = self.template_dir / "atlas"
        if not atlas_root.is_dir():
            logger.debug(f"System: atlas root not found - {atlas_root}")
            return []

        pattern = f"*_space-{space_name}_*.nii.gz"
        candidates: Dict[str, List[Path]] = {}  # atlas_name -> [paths]

        for path in atlas_root.glob(f"**/{pattern}"):
            if not path.name.startswith("atlas-"):
                continue
            # Parse atlas name: atlas-ARM2_space-NMT2Sym_res-05.nii.gz -> ARM2
            name_part = path.stem
            if name_part.endswith(".nii"):
                name_part = name_part[:-4]
            parts = name_part.split("_")
            if not parts or not parts[0].startswith("atlas-"):
                continue
            atlas_name = parts[0].replace("atlas-", "")
            if atlas_name not in candidates:
                candidates[atlas_name] = []
            candidates[atlas_name].append(path)

        result: List[Tuple[str, Path]] = []
        target_res_val = _parse_resolution(template_res) if template_res else None

        for atlas_name, paths in candidates.items():
            if len(paths) == 1:
                result.append((atlas_name, paths[0]))
                continue
            # Multiple resolutions: pick closest to template_res
            if target_res_val is not None:
                best = min(
                    paths,
                    key=lambda p: abs(
                        _parse_resolution(_extract_res_from_atlas_path(p))
                        - target_res_val
                    ),
                )
            else:
                best = sorted(
                    paths,
                    key=lambda p: _extract_res_from_atlas_path(p) or "res-0",
                )[0]
            result.append((atlas_name, best))

        return sorted(result, key=lambda x: x[0])

    def validate_template_spec(self, template_spec: str) -> bool:
        """Check if template specification exists."""
        try:
            self.resolve_template(template_spec)
            return True
        except ValueError:
            return False

    def print_available_templates(self):
        """Print available templates in a user-friendly format."""
        templates = self.list_templates()

        if not templates:
            print("No templates found.")
            return

        print("Available templates:")
        print("-" * 50)

        for template_name, specs in templates.items():
            print(f"{template_name}:")
            for spec in specs:
                print(f"  - {spec}")

        print("\nUsage: --output-space TEMPLATE_SPEC")
        print("Examples:")
        print("  --output-space NMT2Sym")
        print("  --output-space NMT2Sym:res-1")
        print("  --output-space NMT2Sym:res-1:brain")
        print("  --output-space NMT2Sym:hemi-lh:res-1:brain")


# Global template manager instance
_template_manager = None


def get_template_manager(template_dir: Optional[str] = None) -> TemplateManager:
    """Get or create the global template manager instance."""
    global _template_manager
    if _template_manager is None or template_dir is not None:
        _template_manager = TemplateManager(template_dir)
    return _template_manager


# Wrapper functions for backward compatibility
def resolve_template(template_spec: Optional[str] = None, contrast: str = "T1w") -> str:
    """Resolve template specification to file path.

    Wrapper function that uses the global TemplateManager instance.

    Args:
        template_spec: Specification like "NMT2Sym:res-05:brain"
                      If None, uses default "NMT2Sym:res-05:brain"
        contrast: Template contrast (T1w, T2w); see TemplateManager.resolve_template

    Returns:
        Absolute path to template file

    Raises:
        ValueError: If specification is invalid or not found
    """
    return get_template_manager().resolve_template(template_spec, contrast=contrast)


def resolve_template_file(template_spec: Optional[str] = None) -> str:
    """Alias for resolve_template for backward compatibility."""
    return resolve_template(template_spec)


def list_available_templates() -> List[str]:
    """List all available template specifications.

    Wrapper function that uses the global TemplateManager instance.

    Returns:
        List of available template specifications
    """
    return get_template_manager().list_available_templates()


def validate_template_spec(template_spec: str) -> bool:
    """Check if template specification exists.

    Wrapper function that uses the global TemplateManager instance.

    Args:
        template_spec: Template specification to validate

    Returns:
        True if specification exists, False otherwise
    """
    return get_template_manager().validate_template_spec(template_spec)


def print_available_templates():
    """Print available templates in a user-friendly format.

    Wrapper function that uses the global TemplateManager instance.
    """
    return get_template_manager().print_available_templates()


def discover_atlases_in_space(
    space_name: str,
    template_res: Optional[str] = None,
) -> List[Tuple[str, Path]]:
    """Discover atlases in the given template space.

    Wrapper that uses the global TemplateManager instance.

    Args:
        space_name: Template space name (e.g. 'NMT2Sym')
        template_res: Optional resolution spec (e.g. 'res-05')

    Returns:
        List of (atlas_name, atlas_file_path) tuples.
    """
    return get_template_manager().discover_atlases(
        space_name=space_name, template_res=template_res
    )
