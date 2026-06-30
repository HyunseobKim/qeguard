from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx


class _ConfigShim:
    scenario_db_dsn: Optional[str] = None
    scenario_db_schema: Optional[str] = None


config = _ConfigShim()

try:
    import chromadb
    try:
        from chromadb.config import Settings as ChromaSettings
    except Exception:
        ChromaSettings = None
    _HAS_CHROMA = True
except Exception:
    chromadb = None
    ChromaSettings = None
    _HAS_CHROMA = False

try:
    import psycopg2
    from psycopg2.extras import Json as PgJson
    from psycopg2.extras import RealDictCursor
    _HAS_PSYCOPG2 = True
except Exception:
    psycopg2 = None
    PgJson = None
    RealDictCursor = None
    _HAS_PSYCOPG2 = False


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _json_loads(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


def _first_non_empty_text(source: Dict[str, Any], keys: Sequence[str]) -> Optional[str]:
    if not isinstance(source, dict):
        return None
    for key in keys:
        value = source.get(key)
        text = str(value or "").strip()
        if text:
            return text
    return None


def _normalize_workflow_context(value: Any) -> Dict[str, Any]:
    source = value if isinstance(value, dict) else {}
    normalized: Dict[str, Any] = {}
    alias_map = {
        "flowcode_id": ("flowcode_id", "flowcodeId", "template_id", "templateId"),
        "scenario_id": ("scenario_id", "scenarioId", "base_scenario_id", "baseScenarioId"),
        "analyser_id": ("analyser_id", "analyserId"),
        "workflow_kind": ("workflow_kind", "workflowKind", "flowcode_type", "flowcodeType"),
        "workflow_module_id": (
            "workflow_module_id",
            "workflowModuleId",
            "module_id",
            "moduleId",
        ),
        "workflow_node_id": (
            "workflow_node_id",
            "workflowNodeId",
            "node_id",
            "nodeId",
        ),
        "workflow_node_name": (
            "workflow_node_name",
            "workflowNodeName",
            "node_name",
            "nodeName",
        ),
    }
    for target_key, aliases in alias_map.items():
        text = _first_non_empty_text(source, aliases)
        if text:
            normalized[target_key] = text

    extra_source = source.get("extra") if isinstance(source.get("extra"), dict) else {}
    extra_payload: Dict[str, Any] = {}
    for key, raw_value in extra_source.items():
        key_text = str(key or "").strip()
        if not key_text or raw_value is None:
            continue
        if isinstance(raw_value, (str, int, float, bool)):
            extra_payload[key_text] = raw_value
            continue
        text_value = str(raw_value).strip()
        if text_value:
            extra_payload[key_text] = text_value
    if extra_payload:
        normalized["extra"] = extra_payload
    return normalized


def _is_valid_sql_identifier(value: str) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    if not (text[0].isalpha() or text[0] == "_"):
        return False
    for ch in text:
        if not (ch.isalnum() or ch == "_"):
            return False
    return True


def _split_sql_script(script: str) -> List[str]:
    statements: List[str] = []
    buffer: List[str] = []
    in_single = False
    in_double = False
    escape = False
    for ch in str(script or ""):
        if ch == "\\" and not escape:
            escape = True
            buffer.append(ch)
            continue
        if ch == "'" and not in_double and not escape:
            in_single = not in_single
        elif ch == '"' and not in_single and not escape:
            in_double = not in_double
        if ch == ";" and not in_single and not in_double:
            statement = "".join(buffer).strip()
            if statement:
                statements.append(statement)
            buffer = []
            escape = False
            continue
        buffer.append(ch)
        escape = False
    tail = "".join(buffer).strip()
    if tail:
        statements.append(tail)
    return statements


def _to_bool_flag(value: Any) -> Optional[int]:
    if value is None:
        return None
    return 1 if bool(value) else 0


def _from_bool_flag(value: Any) -> Optional[bool]:
    if value is None:
        return None
    return bool(int(value))


def _tokenize(text: str) -> List[str]:
    cleaned = re.sub(r"[^0-9A-Za-z_\.\-]+", " ", str(text or "").lower())
    return [token for token in cleaned.split() if token]


def _token_overlap_score(query: str, doc: str) -> float:
    q_tokens = set(_tokenize(query))
    if not q_tokens:
        return 0.0
    d_token_set = set(_tokenize(doc))
    if not d_token_set:
        return 0.0
    hits = len(q_tokens.intersection(d_token_set))
    return min(hits / max(len(q_tokens), 1), 1.0)


def _build_chroma_client(persist_dir: str):
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    os.environ.setdefault("CHROMA_ANONYMIZED_TELEMETRY", "False")
    if ChromaSettings:
        return chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return chromadb.PersistentClient(path=persist_dir)


class _OllamaEmbeddingClient:
    def __init__(self, base_url: str, model: str, timeout: int = 15) -> None:
        self.base_url = str(base_url or "").rstrip("/")
        self.model = str(model or "").strip()
        self.timeout = max(int(timeout), 5)

    def embed(self, text: str) -> List[float]:
        if not self.base_url or not self.model:
            raise RuntimeError("embedding client configuration is empty.")
        response = httpx.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": text},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        vector = payload.get("embedding")
        if not isinstance(vector, list):
            raise ValueError("embedding response is empty.")
        return vector


class _QeKnowledgeVectorIndex:
    def __init__(
        self,
        *,
        persist_dir: str,
        collection_name: str,
        embedding_client: _OllamaEmbeddingClient,
    ) -> None:
        if not _HAS_CHROMA:
            raise RuntimeError("chromadb is not installed.")
        os.makedirs(persist_dir, exist_ok=True)
        self.embedding_client = embedding_client
        self.client = _build_chroma_client(persist_dir)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def upsert(
        self,
        *,
        record_id: str,
        document: str,
        metadata: Dict[str, Any],
    ) -> None:
        embedding = self.embedding_client.embed(document)
        safe_meta: Dict[str, Any] = {}
        for key, value in (metadata or {}).items():
            if value is None:
                continue
            if isinstance(value, bool):
                safe_meta[key] = int(value)
                continue
            if isinstance(value, (int, float, str)):
                safe_meta[key] = value
                continue
            safe_meta[key] = str(value)
        self.collection.upsert(
            ids=[record_id],
            documents=[document],
            metadatas=[safe_meta],
            embeddings=[embedding],
        )

    def query(self, query_text: str, limit: int = 20) -> Dict[str, float]:
        query = str(query_text or "").strip()
        if not query:
            return {}
        embedding = self.embedding_client.embed(query)
        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=max(1, min(int(limit or 20), 100)),
            include=["distances", "metadatas"],
        )
        ids = result.get("ids") or []
        distances = result.get("distances") or []
        if not ids:
            return {}
        id_row = ids[0] if isinstance(ids, list) and ids else []
        distance_row = distances[0] if isinstance(distances, list) and distances else []
        scored: Dict[str, float] = {}
        for idx, record_id in enumerate(id_row):
            if not record_id:
                continue
            distance = distance_row[idx] if idx < len(distance_row) else None
            distance_float = _safe_float(distance)
            if distance_float is None:
                score = 0.0
            else:
                score = 1.0 / (1.0 + max(distance_float, 0.0))
            scored[str(record_id)] = max(0.0, min(score, 1.0))
        return scored


def _sorted_species_counts(structure: Dict[str, Any]) -> Dict[str, int]:
    atoms = structure.get("atomic_positions") if isinstance(structure, dict) else []
    if not isinstance(atoms, list):
        return {}
    counts: Dict[str, int] = {}
    for atom in atoms:
        if not isinstance(atom, dict):
            continue
        label = str(atom.get("label") or "").strip()
        if not label:
            continue
        counts[label] = int(counts.get(label, 0)) + 1
    return dict(sorted(counts.items(), key=lambda item: item[0]))


def _cell_volume(structure: Dict[str, Any]) -> Optional[float]:
    vectors = structure.get("cell_vectors") if isinstance(structure, dict) else None
    if not isinstance(vectors, list) or len(vectors) != 3:
        return None
    rows: List[Tuple[float, float, float]] = []
    for vector in vectors:
        if not isinstance(vector, list) or len(vector) < 3:
            return None
        v0 = _safe_float(vector[0])
        v1 = _safe_float(vector[1])
        v2 = _safe_float(vector[2])
        if v0 is None or v1 is None or v2 is None:
            return None
        rows.append((v0, v1, v2))
    a1, a2, a3 = rows[0]
    b1, b2, b3 = rows[1]
    c1, c2, c3 = rows[2]
    det = (
        a1 * (b2 * c3 - b3 * c2)
        - a2 * (b1 * c3 - b3 * c1)
        + a3 * (b1 * c2 - b2 * c1)
    )
    return abs(det)


def _build_formula(species_counts: Dict[str, int]) -> str:
    parts: List[str] = []
    for element, count in species_counts.items():
        if count <= 0:
            continue
        if count == 1:
            parts.append(element)
        else:
            parts.append(f"{element}{count}")
    return "".join(parts)


def _coerce_kgrid(value: Any) -> Optional[List[int]]:
    if not isinstance(value, list) or len(value) != 3:
        return None
    out: List[int] = []
    for item in value:
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            return None
    return out


def _build_structure_signature(structure: Dict[str, Any]) -> Dict[str, Any]:
    descriptors = (
        structure.get("descriptors") if isinstance(structure.get("descriptors"), dict) else {}
    )
    descriptor_species = (
        descriptors.get("species_counts")
        if isinstance(descriptors.get("species_counts"), dict)
        else {}
    )
    species_counts = descriptor_species or _sorted_species_counts(structure)
    atom_count = int(sum(species_counts.values()))
    formula = _build_formula(species_counts)
    volume = _safe_float(descriptors.get("cell_volume_bohr3"))
    if volume is None:
        volume = _cell_volume(structure)
    volume_per_atom = _safe_float(descriptors.get("volume_per_atom_bohr3"))
    if volume_per_atom is None and volume is not None and atom_count > 0:
        volume_per_atom = volume / atom_count
    signature_payload = {
        "species": species_counts,
        "atom_count": atom_count,
        "reduced_formula": str(descriptors.get("reduced_formula") or "").strip() or None,
        "volume_per_atom": round(volume_per_atom, 6) if volume_per_atom is not None else None,
        "cell_lengths_bohr": [
            round(float(item), 6)
            for item in (descriptors.get("cell_lengths_bohr") or [])[:3]
            if _safe_float(item) is not None
        ]
        or None,
        "cell_angles_deg": [
            round(float(item), 4)
            for item in (descriptors.get("cell_angles_deg") or [])[:3]
            if _safe_float(item) is not None
        ]
        or None,
        "lattice_anisotropy": (
            round(float(descriptors.get("lattice_anisotropy")), 6)
            if _safe_float(descriptors.get("lattice_anisotropy")) is not None
            else None
        ),
        "nn_distance_min_bohr": (
            round(float(descriptors.get("nn_distance_min_bohr")), 6)
            if _safe_float(descriptors.get("nn_distance_min_bohr")) is not None
            else None
        ),
        "nn_distance_median_bohr": (
            round(float(descriptors.get("nn_distance_median_bohr")), 6)
            if _safe_float(descriptors.get("nn_distance_median_bohr")) is not None
            else None
        ),
        "coordination_proxy_median": (
            round(float(descriptors.get("coordination_proxy_median")), 4)
            if _safe_float(descriptors.get("coordination_proxy_median")) is not None
            else None
        ),
        "spacegroup_number": _safe_int(descriptors.get("spacegroup_number")),
        "spacegroup_symbol": str(descriptors.get("spacegroup_symbol") or "").strip() or None,
        "crystal_system": str(descriptors.get("crystal_system") or "").strip() or None,
        "primitive_cell_lengths_bohr": [
            round(float(item), 6)
            for item in (descriptors.get("primitive_cell_lengths_bohr") or [])[:3]
            if _safe_float(item) is not None
        ]
        or None,
        "primitive_cell_angles_deg": [
            round(float(item), 4)
            for item in (descriptors.get("primitive_cell_angles_deg") or [])[:3]
            if _safe_float(item) is not None
        ]
        or None,
        "primitive_volume_per_atom_bohr3": (
            round(float(descriptors.get("primitive_volume_per_atom_bohr3")), 6)
            if _safe_float(descriptors.get("primitive_volume_per_atom_bohr3")) is not None
            else None
        ),
        "fingerprint_v1": (
            [round(float(item), 6) for item in (descriptors.get("fingerprint_v1") or [])]
            if isinstance(descriptors.get("fingerprint_v1"), list)
            else None
        ),
    }
    signature_hash = hashlib.sha1(
        _json_dumps(signature_payload).encode("utf-8")
    ).hexdigest()
    structure_id = f"st-{signature_hash[:16]}"
    return {
        "structure_id": structure_id,
        "formula": formula,
        "species": species_counts,
        "atom_count": atom_count,
        "volume": volume,
        "volume_per_atom": volume_per_atom,
        "descriptors": descriptors,
        "signature": signature_payload,
    }


def _build_formula_signature(species: Dict[str, int], atom_count: Optional[int]) -> str:
    species_payload = species if isinstance(species, dict) else {}
    atom_count_text = atom_count if atom_count is not None else "NA"
    return f"{_build_formula(species_payload)}|atoms={atom_count_text}"


def _extract_structure_descriptors(structure: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(structure, dict):
        return {}
    descriptors = structure.get("descriptors")
    if isinstance(descriptors, dict):
        return descriptors
    return {}


def _merge_summary_structure(record: Dict[str, Any]) -> Dict[str, Any]:
    payload = dict(record)
    structure = payload.get("structure") if isinstance(payload.get("structure"), dict) else {}
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    summary_structure = (
        summary.get("structure") if isinstance(summary.get("structure"), dict) else {}
    )

    merged_structure = dict(structure)
    if isinstance(summary_structure, dict):
        for key in ("alat_bohr", "cell_vectors", "atomic_positions", "descriptors"):
            if key in summary_structure:
                merged_structure[key] = summary_structure.get(key)
        descriptors = _extract_structure_descriptors(summary_structure)
        if descriptors:
            merged_structure["descriptors"] = descriptors
            descriptor_species = (
                descriptors.get("species_counts")
                if isinstance(descriptors.get("species_counts"), dict)
                else {}
            )
            if descriptor_species:
                merged_structure["species"] = descriptor_species
            descriptor_atom_count = _safe_int(descriptors.get("atom_count"))
            if descriptor_atom_count is not None:
                merged_structure["atom_count"] = descriptor_atom_count
            descriptor_volume = _safe_float(descriptors.get("cell_volume_bohr3"))
            if descriptor_volume is not None:
                merged_structure["volume"] = descriptor_volume
            descriptor_vpa = _safe_float(descriptors.get("volume_per_atom_bohr3"))
            if descriptor_vpa is not None:
                merged_structure["volume_per_atom"] = descriptor_vpa
    payload["structure"] = merged_structure
    return payload


def _fingerprint_vector(structure: Dict[str, Any]) -> Optional[List[float]]:
    descriptors = _extract_structure_descriptors(structure)
    vector = descriptors.get("fingerprint_v1")
    if not isinstance(vector, list) or not vector:
        return None
    out: List[float] = []
    for item in vector:
        value = _safe_float(item)
        if value is None:
            return None
        out.append(float(value))
    return out


def _build_record_search_document(record: Dict[str, Any]) -> str:
    structure = record.get("structure") if isinstance(record.get("structure"), dict) else {}
    calculation = record.get("calculation") if isinstance(record.get("calculation"), dict) else {}
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    quality = record.get("quality") if isinstance(record.get("quality"), dict) else {}
    warnings = record.get("parser_warnings") if isinstance(record.get("parser_warnings"), list) else []
    llm_summary = record.get("llm_summary")
    workflow_context = (
        record.get("workflow_context")
        if isinstance(record.get("workflow_context"), dict)
        else {}
    )
    descriptors = _extract_structure_descriptors(structure)

    sections: List[str] = [
        f"run={record.get('run_id')} node={record.get('node_id')}",
        f"formula={structure.get('formula')} species={_json_dumps(structure.get('species') or {})}",
        f"volume_per_atom={structure.get('volume_per_atom')}",
        (
            "structure_desc:"
            f" reduced_formula={descriptors.get('reduced_formula')}"
            f" species_count={descriptors.get('species_count')}"
            f" cell_lengths={descriptors.get('cell_lengths_bohr')}"
            f" cell_angles={descriptors.get('cell_angles_deg')}"
            f" lattice_anisotropy={descriptors.get('lattice_anisotropy')}"
            f" nn_min={descriptors.get('nn_distance_min_bohr')}"
            f" nn_median={descriptors.get('nn_distance_median_bohr')}"
            f" coordination_proxy={descriptors.get('coordination_proxy_median')}"
            f" spacegroup_number={descriptors.get('spacegroup_number')}"
            f" spacegroup_symbol={descriptors.get('spacegroup_symbol')}"
            f" crystal_system={descriptors.get('crystal_system')}"
            f" primitive_lengths={descriptors.get('primitive_cell_lengths_bohr')}"
            f" primitive_angles={descriptors.get('primitive_cell_angles_deg')}"
            f" primitive_volume_per_atom={descriptors.get('primitive_volume_per_atom_bohr3')}"
            f" fingerprint={descriptors.get('fingerprint_v1')}"
        ),
        (
            "calc:"
            f"type={calculation.get('type')}"
            f" xc={calculation.get('xc_functional')}"
            f" kgrid={calculation.get('kgrid')}"
            f" ecutwfc={calculation.get('ecutwfc_Ry')}"
            f" ecutrho={calculation.get('ecutrho_Ry')}"
            f" smearing={calculation.get('smearing')}"
            f" degauss={calculation.get('degauss_Ry')}"
        ),
        (
            "result:"
            f"converged={result.get('converged')}"
            f" iterations={result.get('iterations')}"
            f" total_energy_ry={result.get('total_energy_Ry')}"
            f" fermi_ev={result.get('fermi_energy_eV')}"
            f" band_gap_ev={result.get('band_gap_eV')}"
            f" is_metal={result.get('is_metal')}"
            f" gap_type={result.get('gap_type')}"
        ),
        (
            "quality:"
            f"reliability={quality.get('reliability')}"
            f" occupation_source={quality.get('occupation_source')}"
            f" warning_count={quality.get('warning_count')}"
        ),
        (
            "workflow:"
            f" flowcode_id={workflow_context.get('flowcode_id')}"
            f" scenario_id={workflow_context.get('scenario_id')}"
            f" analyser_id={workflow_context.get('analyser_id')}"
            f" workflow_kind={workflow_context.get('workflow_kind')}"
            f" workflow_module_id={workflow_context.get('workflow_module_id')}"
            f" workflow_node_id={workflow_context.get('workflow_node_id')}"
            f" workflow_node_name={workflow_context.get('workflow_node_name')}"
        ),
        "warnings: " + "; ".join(str(item) for item in warnings[:8]),
    ]
    if isinstance(llm_summary, dict):
        overview = str(llm_summary.get("overview") or "").strip()
        if overview:
            sections.append("llm_overview: " + overview)
        # Keep LLM search text focused on descriptive content.
        # Generic next-action phrasing tends to add lexical noise without helping retrieval.
        for key in ("key_points", "quality_checks"):
            values = llm_summary.get(key)
            if isinstance(values, list) and values:
                sections.append(f"llm_{key}: " + "; ".join(str(item) for item in values[:5]))
    elif isinstance(llm_summary, str) and llm_summary.strip():
        sections.append("llm_summary: " + llm_summary.strip())
    return "\n".join(section for section in sections if section.strip())


@dataclass
class _RunRecord:
    record_id: str
    run_id: str
    node_id: str
    session_id: Optional[str]
    username: Optional[str]
    scenario_id: Optional[str]
    flowcode_id: Optional[str]
    analyser_id: Optional[str]
    workflow_kind: Optional[str]
    workflow_module_id: Optional[str]
    workflow_node_id: Optional[str]
    workflow_node_name: Optional[str]
    workflow_context: Dict[str, Any]
    structure_id: Optional[str]
    formula: str
    species: Dict[str, int]
    atom_count: Optional[int]
    volume: Optional[float]
    volume_per_atom: Optional[float]
    calculation_type: Optional[str]
    xc_functional: Optional[str]
    kgrid: Optional[List[int]]
    ecutwfc_ry: Optional[float]
    ecutrho_ry: Optional[float]
    smearing: Optional[str]
    degauss_ry: Optional[float]
    converged: Optional[bool]
    iterations: Optional[int]
    total_energy_ry: Optional[float]
    fermi_energy_ev: Optional[float]
    band_gap_ev: Optional[float]
    is_metal: Optional[bool]
    gap_type: Optional[str]
    reliability: Optional[str]
    occupation_source: Optional[str]
    warning_count: int
    parser_warnings: List[str]
    summary: Dict[str, Any]
    llm_summary: Any
    summary_metadata: Dict[str, Any]
    created_at: str
    updated_at: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "run_id": self.run_id,
            "node_id": self.node_id,
            "session_id": self.session_id,
            "username": self.username,
            "workflow_context": self.workflow_context,
            "structure": {
                "structure_id": self.structure_id,
                "formula": self.formula,
                "species": self.species,
                "atom_count": self.atom_count,
                "volume": self.volume,
                "volume_per_atom": self.volume_per_atom,
            },
            "calculation": {
                "type": self.calculation_type,
                "xc_functional": self.xc_functional,
                "kgrid": self.kgrid,
                "ecutwfc_Ry": self.ecutwfc_ry,
                "ecutrho_Ry": self.ecutrho_ry,
                "smearing": self.smearing,
                "degauss_Ry": self.degauss_ry,
            },
            "result": {
                "converged": self.converged,
                "iterations": self.iterations,
                "total_energy_Ry": self.total_energy_ry,
                "fermi_energy_eV": self.fermi_energy_ev,
                "band_gap_eV": self.band_gap_ev,
                "is_metal": self.is_metal,
                "gap_type": self.gap_type,
            },
            "quality": {
                "reliability": self.reliability,
                "occupation_source": self.occupation_source,
                "warning_count": self.warning_count,
            },
            "parser_warnings": list(self.parser_warnings),
            "summary": self.summary,
            "llm_summary": self.llm_summary,
            "summary_metadata": self.summary_metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class SqliteQeKnowledgeStore:
    def __init__(self, db_path: str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._vector_enabled = self._resolve_bool_env("QE_KNOWLEDGE_VECTOR_ENABLED", True)
        self._vector_backend: Optional[_QeKnowledgeVectorIndex] = self._build_vector_backend()
        self._ensure_schema()

    @staticmethod
    def _resolve_bool_env(name: str, default: bool) -> bool:
        raw = str(os.getenv(name) or "").strip().lower()
        if not raw:
            return default
        if raw in {"1", "true", "t", "yes", "y", "on"}:
            return True
        if raw in {"0", "false", "f", "no", "n", "off"}:
            return False
        return default

    def _build_vector_backend(self) -> Optional[_QeKnowledgeVectorIndex]:
        if not self._vector_enabled:
            return None
        if not _HAS_CHROMA:
            return None
        persist_dir = str(os.getenv("QE_KNOWLEDGE_VECTOR_DIR") or "").strip()
        if not persist_dir:
            persist_dir = str(self.db_path.parent / "vector_store")
        collection_name = (
            str(os.getenv("QE_KNOWLEDGE_VECTOR_COLLECTION") or "").strip()
            or "qe_knowledge_runs"
        )
        embedding_model = str(os.getenv("QE_KNOWLEDGE_EMBED_MODEL") or "").strip()
        if not embedding_model:
            embedding_model = str(os.getenv("CHROMA_EMBED_MODEL") or "").strip()
        if not embedding_model:
            embedding_model = "nomic-embed-text"
        model_url = str(os.getenv("QE_KNOWLEDGE_MODEL_URL") or "").strip()
        if not model_url:
            model_url = str(os.getenv("MODEL_URL") or "").strip() or "http://localhost:11434"
        timeout_raw = str(os.getenv("QE_KNOWLEDGE_VECTOR_TIMEOUT_SEC") or "").strip()
        try:
            timeout = int(float(timeout_raw)) if timeout_raw else 15
        except ValueError:
            timeout = 15
        try:
            embedding_client = _OllamaEmbeddingClient(
                base_url=model_url,
                model=embedding_model,
                timeout=timeout,
            )
            return _QeKnowledgeVectorIndex(
                persist_dir=persist_dir,
                collection_name=collection_name,
                embedding_client=embedding_client,
            )
        except Exception:
            return None

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS qe_structures (
                        structure_id TEXT PRIMARY KEY,
                        formula TEXT NOT NULL,
                        species_json TEXT NOT NULL,
                        atom_count INTEGER,
                        volume REAL,
                        volume_per_atom REAL,
                        signature_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS qe_runs (
                        record_id TEXT PRIMARY KEY,
                        run_id TEXT NOT NULL,
                        node_id TEXT NOT NULL,
                        session_id TEXT,
                        username TEXT,
                        scenario_id TEXT,
                        flowcode_id TEXT,
                        analyser_id TEXT,
                        workflow_kind TEXT,
                        workflow_module_id TEXT,
                        workflow_node_id TEXT,
                        workflow_node_name TEXT,
                        workflow_context_json TEXT NOT NULL DEFAULT '{}',
                        structure_id TEXT,
                        calculation_type TEXT,
                        xc_functional TEXT,
                        kgrid_json TEXT,
                        ecutwfc_ry REAL,
                        ecutrho_ry REAL,
                        smearing TEXT,
                        degauss_ry REAL,
                        converged INTEGER,
                        iterations INTEGER,
                        total_energy_ry REAL,
                        fermi_energy_ev REAL,
                        band_gap_ev REAL,
                        is_metal INTEGER,
                        gap_type TEXT,
                        reliability TEXT,
                        occupation_source TEXT,
                        warning_count INTEGER NOT NULL DEFAULT 0,
                        parser_warnings_json TEXT NOT NULL DEFAULT '[]',
                        summary_json TEXT NOT NULL,
                        llm_summary_json TEXT,
                        summary_metadata_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        UNIQUE(run_id, node_id),
                        FOREIGN KEY(structure_id) REFERENCES qe_structures(structure_id)
                    );
                    """
                )
                existing_columns = {
                    str(row["name"])
                    for row in conn.execute("PRAGMA table_info(qe_runs)").fetchall()
                }
                required_columns = {
                    "scenario_id": "TEXT",
                    "flowcode_id": "TEXT",
                    "analyser_id": "TEXT",
                    "workflow_kind": "TEXT",
                    "workflow_module_id": "TEXT",
                    "workflow_node_id": "TEXT",
                    "workflow_node_name": "TEXT",
                    "workflow_context_json": "TEXT NOT NULL DEFAULT '{}'",
                }
                for column_name, column_spec in required_columns.items():
                    if column_name in existing_columns:
                        continue
                    conn.execute(
                        f"ALTER TABLE qe_runs ADD COLUMN {column_name} {column_spec}"
                    )
                conn.executescript(
                    """
                    CREATE INDEX IF NOT EXISTS idx_qe_runs_structure_id
                        ON qe_runs(structure_id);
                    CREATE INDEX IF NOT EXISTS idx_qe_runs_formula_lookup
                        ON qe_structures(formula, volume_per_atom);
                    CREATE INDEX IF NOT EXISTS idx_qe_runs_quality
                        ON qe_runs(converged, reliability, warning_count);
                    CREATE INDEX IF NOT EXISTS idx_qe_runs_band_gap
                        ON qe_runs(is_metal, band_gap_ev);
                    CREATE INDEX IF NOT EXISTS idx_qe_runs_updated_at
                        ON qe_runs(updated_at);
                    CREATE INDEX IF NOT EXISTS idx_qe_runs_scenario
                        ON qe_runs(scenario_id, workflow_kind, updated_at);
                    CREATE INDEX IF NOT EXISTS idx_qe_runs_flowcode
                        ON qe_runs(flowcode_id, updated_at);
                    CREATE INDEX IF NOT EXISTS idx_qe_runs_analyser
                        ON qe_runs(analyser_id, updated_at);
                    """
                )
                conn.commit()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> _RunRecord:
        return _RunRecord(
            record_id=str(row["record_id"]),
            run_id=str(row["run_id"]),
            node_id=str(row["node_id"]),
            session_id=row["session_id"],
            username=row["username"],
            scenario_id=row["scenario_id"],
            flowcode_id=row["flowcode_id"],
            analyser_id=row["analyser_id"],
            workflow_kind=row["workflow_kind"],
            workflow_module_id=row["workflow_module_id"],
            workflow_node_id=row["workflow_node_id"],
            workflow_node_name=row["workflow_node_name"],
            workflow_context=_normalize_workflow_context(
                _json_loads(row["workflow_context_json"], {})
            ),
            structure_id=row["structure_id"],
            formula=str(row["formula"] or ""),
            species=_json_loads(row["species_json"], {}),
            atom_count=_safe_int(row["atom_count"]),
            volume=_safe_float(row["volume"]),
            volume_per_atom=_safe_float(row["volume_per_atom"]),
            calculation_type=row["calculation_type"],
            xc_functional=row["xc_functional"],
            kgrid=_json_loads(row["kgrid_json"], None),
            ecutwfc_ry=_safe_float(row["ecutwfc_ry"]),
            ecutrho_ry=_safe_float(row["ecutrho_ry"]),
            smearing=row["smearing"],
            degauss_ry=_safe_float(row["degauss_ry"]),
            converged=_from_bool_flag(row["converged"]),
            iterations=_safe_int(row["iterations"]),
            total_energy_ry=_safe_float(row["total_energy_ry"]),
            fermi_energy_ev=_safe_float(row["fermi_energy_ev"]),
            band_gap_ev=_safe_float(row["band_gap_ev"]),
            is_metal=_from_bool_flag(row["is_metal"]),
            gap_type=row["gap_type"],
            reliability=row["reliability"],
            occupation_source=row["occupation_source"],
            warning_count=int(row["warning_count"] or 0),
            parser_warnings=_json_loads(row["parser_warnings_json"], []),
            summary=_json_loads(row["summary_json"], {}),
            llm_summary=_json_loads(row["llm_summary_json"], None),
            summary_metadata=_json_loads(row["summary_metadata_json"], {}),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    @staticmethod
    def _compute_quality_metrics(record: Dict[str, Any]) -> Dict[str, Any]:
        result = record.get("result") if isinstance(record.get("result"), dict) else {}
        calculation = record.get("calculation") if isinstance(record.get("calculation"), dict) else {}
        quality = record.get("quality") if isinstance(record.get("quality"), dict) else {}
        warnings = record.get("parser_warnings") if isinstance(record.get("parser_warnings"), list) else []

        score = 0.0
        components: Dict[str, float] = {}

        converged = result.get("converged")
        if converged is True:
            components["convergence"] = 40.0
        elif converged is False:
            components["convergence"] = 0.0
        else:
            components["convergence"] = 12.0

        reliability = str(quality.get("reliability") or "").strip().lower()
        if reliability == "high":
            components["bandgap_reliability"] = 25.0
        elif reliability == "medium":
            components["bandgap_reliability"] = 16.0
        elif reliability == "low":
            components["bandgap_reliability"] = 8.0
        else:
            components["bandgap_reliability"] = 10.0

        warning_penalty = min(len(warnings) * 3.5, 20.0)
        components["warning_penalty"] = -warning_penalty

        iterations = _safe_int(result.get("iterations"))
        iteration_score = 10.0
        if iterations is not None:
            if iterations > 120:
                iteration_score = 1.0
            elif iterations > 80:
                iteration_score = 4.0
            elif iterations > 50:
                iteration_score = 7.0
            elif iterations <= 15:
                iteration_score = 10.0
        components["scf_efficiency"] = iteration_score

        kgrid = _coerce_kgrid(calculation.get("kgrid"))
        kgrid_score = 8.0
        if isinstance(kgrid, list):
            k_total = kgrid[0] * kgrid[1] * kgrid[2]
            if k_total <= 8:
                kgrid_score = 3.0
            elif k_total <= 27:
                kgrid_score = 5.0
            elif k_total <= 64:
                kgrid_score = 7.0
            else:
                kgrid_score = 8.0
        components["kgrid_adequacy"] = kgrid_score

        gap = _safe_float(result.get("band_gap_eV"))
        is_metal = result.get("is_metal")
        consistency_score = 7.0
        if is_metal is True and gap is not None and gap > 0.15:
            consistency_score = 2.0
        elif is_metal is False and gap is not None and gap < 1.0e-4:
            consistency_score = 2.0
        components["electronic_consistency"] = consistency_score

        ratio_score = 10.0
        ecutwfc = _safe_float(calculation.get("ecutwfc_Ry"))
        ecutrho = _safe_float(calculation.get("ecutrho_Ry"))
        if ecutwfc is not None and ecutwfc > 0 and ecutrho is not None:
            ratio = ecutrho / ecutwfc
            if ratio < 3.0:
                ratio_score = 3.0
            elif ratio < 4.0:
                ratio_score = 6.0
            elif ratio > 20.0:
                ratio_score = 6.0
        components["cutoff_ratio"] = ratio_score

        for value in components.values():
            score += value
        score = max(0.0, min(score, 100.0))

        grade = "A"
        if score < 40:
            grade = "D"
        elif score < 55:
            grade = "C"
        elif score < 75:
            grade = "B"
        return {
            "score": round(score, 2),
            "grade": grade,
            "components": components,
        }

    def _enrich_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        payload = _merge_summary_structure(record)
        quality = payload.get("quality") if isinstance(payload.get("quality"), dict) else {}
        metrics = self._compute_quality_metrics(payload)
        quality_payload = dict(quality)
        quality_payload["score"] = metrics["score"]
        quality_payload["grade"] = metrics["grade"]
        quality_payload["score_components"] = metrics["components"]
        payload["quality"] = quality_payload
        payload["search_text"] = _build_record_search_document(payload)
        return payload

    def _upsert_vector_document(self, record: Dict[str, Any]) -> None:
        backend = self._vector_backend
        if backend is None:
            return
        text = str(record.get("search_text") or "").strip()
        if not text:
            return
        structure = record.get("structure") if isinstance(record.get("structure"), dict) else {}
        calc = record.get("calculation") if isinstance(record.get("calculation"), dict) else {}
        result = record.get("result") if isinstance(record.get("result"), dict) else {}
        quality = record.get("quality") if isinstance(record.get("quality"), dict) else {}
        workflow_context = (
            record.get("workflow_context")
            if isinstance(record.get("workflow_context"), dict)
            else {}
        )
        metadata = {
            "run_id": record.get("run_id"),
            "node_id": record.get("node_id"),
            "formula": structure.get("formula"),
            "scenario_id": workflow_context.get("scenario_id"),
            "flowcode_id": workflow_context.get("flowcode_id"),
            "analyser_id": workflow_context.get("analyser_id"),
            "workflow_kind": workflow_context.get("workflow_kind"),
            "xc_functional": calc.get("xc_functional"),
            "converged": result.get("converged"),
            "is_metal": result.get("is_metal"),
            "reliability": quality.get("reliability"),
            "quality_grade": quality.get("grade"),
        }
        backend.upsert(
            record_id=str(record.get("record_id") or ""),
            document=text,
            metadata=metadata,
        )

    def _fetch_run_row(
        self,
        conn: sqlite3.Connection,
        *,
        run_id: str,
        node_id: str,
    ) -> Optional[sqlite3.Row]:
        return conn.execute(
            """
            SELECT
                r.*,
                s.formula,
                s.species_json,
                s.atom_count,
                s.volume,
                s.volume_per_atom
            FROM qe_runs r
            LEFT JOIN qe_structures s ON s.structure_id = r.structure_id
            WHERE r.run_id = ? AND r.node_id = ?
            """,
            (run_id, node_id),
        ).fetchone()

    def upsert_analysis_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("payload must be a dict.")
        summary = payload.get("summary")
        if not isinstance(summary, dict) or not summary:
            raise ValueError("summary payload is required.")
        return self.upsert_run(
            run_id=str(payload.get("run_id") or ""),
            node_id=str(payload.get("node_id") or ""),
            session_id=payload.get("session_id"),
            username=payload.get("username"),
            summary=summary,
            llm_summary=payload.get("llm_summary"),
            summary_metadata=payload.get("summary_metadata"),
            parser_warnings=payload.get("parser_warnings"),
            band_gap_reliability=payload.get("band_gap_reliability"),
            workflow_context=payload.get("workflow_context"),
        )

    def upsert_run(
        self,
        *,
        run_id: str,
        node_id: str,
        session_id: Optional[str],
        username: Optional[str],
        summary: Dict[str, Any],
        llm_summary: Any = None,
        summary_metadata: Optional[Dict[str, Any]] = None,
        parser_warnings: Optional[Sequence[Any]] = None,
        band_gap_reliability: Optional[Dict[str, Any]] = None,
        workflow_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        run_id_text = str(run_id or "").strip()
        node_id_text = str(node_id or "").strip()
        if not run_id_text or not node_id_text:
            raise ValueError("run_id and node_id are required.")
        if not isinstance(summary, dict) or not summary:
            raise ValueError("summary must be a non-empty dict.")

        calculation = summary.get("calculation") if isinstance(summary.get("calculation"), dict) else {}
        structure = summary.get("structure") if isinstance(summary.get("structure"), dict) else {}
        scf_result = summary.get("scf_result") if isinstance(summary.get("scf_result"), dict) else {}
        electronic = (
            summary.get("electronic_structure")
            if isinstance(summary.get("electronic_structure"), dict)
            else {}
        )

        signature = _build_structure_signature(structure)
        structure_id = str(signature.get("structure_id") or "")
        kgrid = _coerce_kgrid(calculation.get("kgrid"))

        warnings_payload: List[str] = []
        if isinstance(parser_warnings, list):
            warnings_payload = [str(item) for item in parser_warnings if str(item).strip()]

        reliability_payload = (
            band_gap_reliability
            if isinstance(band_gap_reliability, dict)
            else {}
        )
        reliability = str(reliability_payload.get("reliability") or "").strip() or None
        occupation_source = (
            str(reliability_payload.get("occupation_source") or "").strip() or None
        )

        now_iso = _utc_now_iso()
        record_id = f"{run_id_text}:{node_id_text}"
        normalized_workflow_context = _normalize_workflow_context(workflow_context or {})

        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO qe_structures(
                        structure_id,
                        formula,
                        species_json,
                        atom_count,
                        volume,
                        volume_per_atom,
                        signature_json,
                        created_at,
                        updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(structure_id) DO UPDATE SET
                        formula = excluded.formula,
                        species_json = excluded.species_json,
                        atom_count = excluded.atom_count,
                        volume = excluded.volume,
                        volume_per_atom = excluded.volume_per_atom,
                        signature_json = excluded.signature_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        structure_id,
                        str(signature.get("formula") or ""),
                        _json_dumps(signature.get("species") or {}),
                        _safe_int(signature.get("atom_count")),
                        _safe_float(signature.get("volume")),
                        _safe_float(signature.get("volume_per_atom")),
                        _json_dumps(signature.get("signature") or {}),
                        now_iso,
                        now_iso,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO qe_runs(
                        record_id,
                        run_id,
                        node_id,
                        session_id,
                        username,
                        scenario_id,
                        flowcode_id,
                        analyser_id,
                        workflow_kind,
                        workflow_module_id,
                        workflow_node_id,
                        workflow_node_name,
                        workflow_context_json,
                        structure_id,
                        calculation_type,
                        xc_functional,
                        kgrid_json,
                        ecutwfc_ry,
                        ecutrho_ry,
                        smearing,
                        degauss_ry,
                        converged,
                        iterations,
                        total_energy_ry,
                        fermi_energy_ev,
                        band_gap_ev,
                        is_metal,
                        gap_type,
                        reliability,
                        occupation_source,
                        warning_count,
                        parser_warnings_json,
                        summary_json,
                        llm_summary_json,
                        summary_metadata_json,
                        created_at,
                        updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id, node_id) DO UPDATE SET
                        record_id = excluded.record_id,
                        session_id = excluded.session_id,
                        username = excluded.username,
                        scenario_id = excluded.scenario_id,
                        flowcode_id = excluded.flowcode_id,
                        analyser_id = excluded.analyser_id,
                        workflow_kind = excluded.workflow_kind,
                        workflow_module_id = excluded.workflow_module_id,
                        workflow_node_id = excluded.workflow_node_id,
                        workflow_node_name = excluded.workflow_node_name,
                        workflow_context_json = excluded.workflow_context_json,
                        structure_id = excluded.structure_id,
                        calculation_type = excluded.calculation_type,
                        xc_functional = excluded.xc_functional,
                        kgrid_json = excluded.kgrid_json,
                        ecutwfc_ry = excluded.ecutwfc_ry,
                        ecutrho_ry = excluded.ecutrho_ry,
                        smearing = excluded.smearing,
                        degauss_ry = excluded.degauss_ry,
                        converged = excluded.converged,
                        iterations = excluded.iterations,
                        total_energy_ry = excluded.total_energy_ry,
                        fermi_energy_ev = excluded.fermi_energy_ev,
                        band_gap_ev = excluded.band_gap_ev,
                        is_metal = excluded.is_metal,
                        gap_type = excluded.gap_type,
                        reliability = excluded.reliability,
                        occupation_source = excluded.occupation_source,
                        warning_count = excluded.warning_count,
                        parser_warnings_json = excluded.parser_warnings_json,
                        summary_json = excluded.summary_json,
                        llm_summary_json = excluded.llm_summary_json,
                        summary_metadata_json = excluded.summary_metadata_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        record_id,
                        run_id_text,
                        node_id_text,
                        str(session_id or "").strip() or None,
                        str(username or "").strip() or None,
                        normalized_workflow_context.get("scenario_id"),
                        normalized_workflow_context.get("flowcode_id"),
                        normalized_workflow_context.get("analyser_id"),
                        normalized_workflow_context.get("workflow_kind"),
                        normalized_workflow_context.get("workflow_module_id"),
                        normalized_workflow_context.get("workflow_node_id"),
                        normalized_workflow_context.get("workflow_node_name"),
                        _json_dumps(normalized_workflow_context or {}),
                        structure_id,
                        str(calculation.get("type") or "").strip() or None,
                        str(calculation.get("xc_functional") or "").strip() or None,
                        _json_dumps(kgrid) if kgrid else None,
                        _safe_float(calculation.get("ecutwfc_Ry")),
                        _safe_float(calculation.get("ecutrho_Ry")),
                        str(calculation.get("smearing") or "").strip() or None,
                        _safe_float(calculation.get("degauss_Ry")),
                        _to_bool_flag(scf_result.get("converged")),
                        _safe_int(scf_result.get("iterations")),
                        _safe_float(scf_result.get("total_energy_Ry")),
                        _safe_float(scf_result.get("fermi_energy_eV")),
                        _safe_float(electronic.get("band_gap_eV")),
                        _to_bool_flag(electronic.get("is_metal")),
                        str(electronic.get("gap_type") or "").strip() or None,
                        reliability,
                        occupation_source,
                        len(warnings_payload),
                        _json_dumps(warnings_payload),
                        _json_dumps(summary),
                        _json_dumps(llm_summary) if llm_summary is not None else None,
                        _json_dumps(summary_metadata or {}),
                        now_iso,
                        now_iso,
                    ),
                )
                conn.commit()
                row = self._fetch_run_row(
                    conn,
                    run_id=run_id_text,
                    node_id=node_id_text,
                )
                if row is None:
                    raise RuntimeError("stored record could not be found.")
                record = self._enrich_record(self._row_to_record(row).to_dict())
        self._upsert_vector_document(record)
        return record

    def get_run(self, *, run_id: str, node_id: str) -> Optional[Dict[str, Any]]:
        run_id_text = str(run_id or "").strip()
        node_id_text = str(node_id or "").strip()
        if not run_id_text or not node_id_text:
            return None
        with self._lock:
            with self._connect() as conn:
                row = self._fetch_run_row(
                    conn,
                    run_id=run_id_text,
                    node_id=node_id_text,
                )
                if row is None:
                    return None
                return self._enrich_record(self._row_to_record(row).to_dict())

    @staticmethod
    def _kgrid_distance(left: Optional[List[int]], right: Optional[List[int]]) -> float:
        if not isinstance(left, list) or not isinstance(right, list):
            return 1.0
        if len(left) != 3 or len(right) != 3:
            return 1.0
        diff = abs(left[0] - right[0]) + abs(left[1] - right[1]) + abs(left[2] - right[2])
        scale = max(sum(abs(item) for item in left), 1)
        return min(diff / scale, 1.0)

    @staticmethod
    def _relative_diff(left: Optional[float], right: Optional[float]) -> float:
        if left is None or right is None:
            return 1.0
        denom = max(abs(left), 1.0e-9)
        return min(abs(left - right) / denom, 1.0)

    @staticmethod
    def _fingerprint_distance(
        left: Optional[List[float]],
        right: Optional[List[float]],
    ) -> float:
        if not isinstance(left, list) or not isinstance(right, list):
            return 1.0
        if not left or not right:
            return 1.0
        dim = min(len(left), len(right))
        if dim <= 0:
            return 1.0
        diffs: List[float] = []
        for idx in range(dim):
            lval = _safe_float(left[idx])
            rval = _safe_float(right[idx])
            if lval is None or rval is None:
                continue
            denom = max(abs(lval), abs(rval), 1.0)
            diffs.append(min(abs(lval - rval) / denom, 1.0))
        if not diffs:
            return 1.0
        return min(sum(diffs) / len(diffs), 1.0)

    def _similarity_score(
        self,
        base: Dict[str, Any],
        candidate: Dict[str, Any],
    ) -> float:
        base_structure = base.get("structure") if isinstance(base.get("structure"), dict) else {}
        cand_structure = (
            candidate.get("structure") if isinstance(candidate.get("structure"), dict) else {}
        )
        base_calc = base.get("calculation") if isinstance(base.get("calculation"), dict) else {}
        cand_calc = (
            candidate.get("calculation") if isinstance(candidate.get("calculation"), dict) else {}
        )
        base_result = base.get("result") if isinstance(base.get("result"), dict) else {}
        cand_result = (
            candidate.get("result") if isinstance(candidate.get("result"), dict) else {}
        )
        cand_quality = candidate.get("quality") if isinstance(candidate.get("quality"), dict) else {}
        base_descriptors = _extract_structure_descriptors(base_structure)
        cand_descriptors = _extract_structure_descriptors(cand_structure)
        base_fingerprint = _fingerprint_vector(base_structure)
        cand_fingerprint = _fingerprint_vector(cand_structure)

        score = 1.0
        base_formula = str(base_structure.get("formula") or "").strip()
        cand_formula = str(cand_structure.get("formula") or "").strip()
        if base_formula and cand_formula and base_formula != cand_formula:
            score -= 0.5
        base_reduced = str(base_descriptors.get("reduced_formula") or "").strip()
        cand_reduced = str(cand_descriptors.get("reduced_formula") or "").strip()
        if base_reduced and cand_reduced and base_reduced != cand_reduced:
            score -= 0.15

        score -= 0.25 * self._relative_diff(
            _safe_float(base_structure.get("volume_per_atom")),
            _safe_float(cand_structure.get("volume_per_atom")),
        )
        score -= 0.08 * self._relative_diff(
            _safe_float(base_descriptors.get("lattice_anisotropy")),
            _safe_float(cand_descriptors.get("lattice_anisotropy")),
        )
        score -= 0.12 * self._relative_diff(
            _safe_float(base_descriptors.get("primitive_volume_per_atom_bohr3")),
            _safe_float(cand_descriptors.get("primitive_volume_per_atom_bohr3")),
        )
        score -= 0.08 * self._relative_diff(
            _safe_float(base_descriptors.get("nn_distance_median_bohr")),
            _safe_float(cand_descriptors.get("nn_distance_median_bohr")),
        )
        score -= 0.06 * self._relative_diff(
            _safe_float(base_descriptors.get("coordination_proxy_median")),
            _safe_float(cand_descriptors.get("coordination_proxy_median")),
        )
        score -= 0.12 * self._fingerprint_distance(base_fingerprint, cand_fingerprint)
        score -= 0.2 * self._kgrid_distance(
            _coerce_kgrid(base_calc.get("kgrid")),
            _coerce_kgrid(cand_calc.get("kgrid")),
        )
        score -= 0.15 * self._relative_diff(
            _safe_float(base_calc.get("ecutwfc_Ry")),
            _safe_float(cand_calc.get("ecutwfc_Ry")),
        )
        score -= 0.1 * self._relative_diff(
            _safe_float(base_result.get("band_gap_eV")),
            _safe_float(cand_result.get("band_gap_eV")),
        )
        score -= 0.1 * self._relative_diff(
            _safe_float(base_result.get("total_energy_Ry")),
            _safe_float(cand_result.get("total_energy_Ry")),
        )

        if str(base_calc.get("xc_functional") or "").strip().lower() == str(
            cand_calc.get("xc_functional") or ""
        ).strip().lower():
            score += 0.1
        base_spacegroup = _safe_int(base_descriptors.get("spacegroup_number"))
        cand_spacegroup = _safe_int(cand_descriptors.get("spacegroup_number"))
        if base_spacegroup is not None and cand_spacegroup is not None:
            if base_spacegroup == cand_spacegroup:
                score += 0.08
            else:
                score -= 0.08
        base_crystal_system = str(base_descriptors.get("crystal_system") or "").strip().lower()
        cand_crystal_system = str(cand_descriptors.get("crystal_system") or "").strip().lower()
        if base_crystal_system and cand_crystal_system:
            if base_crystal_system == cand_crystal_system:
                score += 0.03
            else:
                score -= 0.03
        base_species_count = _safe_int(base_descriptors.get("species_count"))
        cand_species_count = _safe_int(cand_descriptors.get("species_count"))
        if base_species_count is not None and cand_species_count is not None:
            if base_species_count == cand_species_count:
                score += 0.03
            else:
                score -= 0.03
        if cand_result.get("converged") is True:
            score += 0.05
        reliability = str(cand_quality.get("reliability") or "").strip().lower()
        if reliability == "high":
            score += 0.05
        elif reliability == "medium":
            score += 0.02
        return max(0.0, min(1.0, score))

    def _structure_similarity_score(
        self,
        base_structure: Dict[str, Any],
        candidate: Dict[str, Any],
    ) -> float:
        probe_structure = (
            base_structure if isinstance(base_structure, dict) else {}
        )
        cand_structure = (
            candidate.get("structure") if isinstance(candidate.get("structure"), dict) else {}
        )
        probe_descriptors = _extract_structure_descriptors(probe_structure)
        cand_descriptors = _extract_structure_descriptors(cand_structure)
        probe_fingerprint = _fingerprint_vector(probe_structure)
        cand_fingerprint = _fingerprint_vector(cand_structure)

        score = 1.0
        probe_formula = str(probe_structure.get("formula") or "").strip()
        cand_formula = str(cand_structure.get("formula") or "").strip()
        if probe_formula and cand_formula and probe_formula != cand_formula:
            score -= 0.5
        probe_reduced = str(probe_descriptors.get("reduced_formula") or "").strip()
        cand_reduced = str(cand_descriptors.get("reduced_formula") or "").strip()
        if probe_reduced and cand_reduced and probe_reduced != cand_reduced:
            score -= 0.15

        score -= 0.25 * self._relative_diff(
            _safe_float(probe_structure.get("volume_per_atom")),
            _safe_float(cand_structure.get("volume_per_atom")),
        )
        score -= 0.08 * self._relative_diff(
            _safe_float(probe_descriptors.get("lattice_anisotropy")),
            _safe_float(cand_descriptors.get("lattice_anisotropy")),
        )
        score -= 0.12 * self._relative_diff(
            _safe_float(probe_descriptors.get("primitive_volume_per_atom_bohr3")),
            _safe_float(cand_descriptors.get("primitive_volume_per_atom_bohr3")),
        )
        score -= 0.08 * self._relative_diff(
            _safe_float(probe_descriptors.get("nn_distance_median_bohr")),
            _safe_float(cand_descriptors.get("nn_distance_median_bohr")),
        )
        score -= 0.06 * self._relative_diff(
            _safe_float(probe_descriptors.get("coordination_proxy_median")),
            _safe_float(cand_descriptors.get("coordination_proxy_median")),
        )
        score -= 0.12 * self._fingerprint_distance(probe_fingerprint, cand_fingerprint)

        probe_spacegroup = _safe_int(probe_descriptors.get("spacegroup_number"))
        cand_spacegroup = _safe_int(cand_descriptors.get("spacegroup_number"))
        if probe_spacegroup is not None and cand_spacegroup is not None:
            if probe_spacegroup == cand_spacegroup:
                score += 0.08
            else:
                score -= 0.08
        probe_system = str(probe_descriptors.get("crystal_system") or "").strip().lower()
        cand_system = str(cand_descriptors.get("crystal_system") or "").strip().lower()
        if probe_system and cand_system:
            if probe_system == cand_system:
                score += 0.03
            else:
                score -= 0.03
        probe_species_count = _safe_int(probe_descriptors.get("species_count"))
        cand_species_count = _safe_int(cand_descriptors.get("species_count"))
        if probe_species_count is not None and cand_species_count is not None:
            if probe_species_count == cand_species_count:
                score += 0.03
            else:
                score -= 0.03
        return max(0.0, min(1.0, score))

    def find_similar_runs(
        self,
        *,
        run_id: str,
        node_id: str,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        base = self.get_run(run_id=run_id, node_id=node_id)
        if base is None:
            return []

        base_structure = base.get("structure") if isinstance(base.get("structure"), dict) else {}
        base_formula = str(base_structure.get("formula") or "").strip()
        base_structure_id = str(base_structure.get("structure_id") or "").strip()

        sql = """
            SELECT
                r.*,
                s.formula,
                s.species_json,
                s.atom_count,
                s.volume,
                s.volume_per_atom
            FROM qe_runs r
            LEFT JOIN qe_structures s ON s.structure_id = r.structure_id
            WHERE NOT (r.run_id = ? AND r.node_id = ?)
        """
        params: List[Any] = [str(run_id), str(node_id)]
        if base_formula:
            sql += " AND (s.formula = ? OR r.structure_id = ?)"
            params.extend([base_formula, base_structure_id])
        sql += " ORDER BY r.updated_at DESC LIMIT 200"

        candidates: List[Dict[str, Any]] = []
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(sql, tuple(params)).fetchall()
        for row in rows:
            record = self._enrich_record(self._row_to_record(row).to_dict())
            record["similarity_score"] = self._similarity_score(base, record)
            candidates.append(record)

        candidates.sort(
            key=lambda item: (
                float(item.get("similarity_score") or 0.0),
                str(item.get("updated_at") or ""),
            ),
            reverse=True,
        )
        safe_limit = max(1, min(int(limit or 5), 30))
        return candidates[:safe_limit]

    def find_similar_by_structure(
        self,
        *,
        structure: Dict[str, Any],
        limit: int = 5,
        candidate_limit: int = 200,
        converged_only: bool = False,
    ) -> List[Dict[str, Any]]:
        probe = {"structure": dict(structure or {})}
        probe_structure = probe.get("structure") if isinstance(probe.get("structure"), dict) else {}
        probe_formula = str(probe_structure.get("formula") or "").strip()
        safe_candidate_limit = max(1, min(int(candidate_limit or 200), 400))

        base_sql = """
            SELECT
                r.*,
                s.formula,
                s.species_json,
                s.atom_count,
                s.volume,
                s.volume_per_atom
            FROM qe_runs r
            LEFT JOIN qe_structures s ON s.structure_id = r.structure_id
        """
        exact_where: List[str] = []
        exact_params: List[Any] = []
        broad_where: List[str] = []
        broad_params: List[Any] = []
        if probe_formula:
            exact_where.append("s.formula = ?")
            exact_params.append(probe_formula)
        if converged_only:
            exact_where.append("r.converged = 1")
            broad_where.append("r.converged = 1")

        exact_sql = base_sql
        if exact_where:
            exact_sql += " WHERE " + " AND ".join(exact_where)
        exact_sql += " ORDER BY r.updated_at DESC LIMIT ?"
        exact_params.append(safe_candidate_limit)

        broad_sql = base_sql
        if broad_where:
            broad_sql += " WHERE " + " AND ".join(broad_where)
        broad_sql += " ORDER BY r.updated_at DESC LIMIT ?"
        broad_params.append(max(safe_candidate_limit * 3, safe_candidate_limit))

        rows: List[sqlite3.Row] = []
        with self._lock:
            with self._connect() as conn:
                exact_rows = conn.execute(exact_sql, tuple(exact_params)).fetchall()
                rows.extend(exact_rows)
                if len(rows) < safe_candidate_limit:
                    broad_rows = conn.execute(broad_sql, tuple(broad_params)).fetchall()
                    seen_record_ids = {str(row["record_id"]) for row in rows}
                    for row in broad_rows:
                        record_id = str(row["record_id"])
                        if record_id in seen_record_ids:
                            continue
                        rows.append(row)
                        seen_record_ids.add(record_id)
                        if len(rows) >= max(safe_candidate_limit * 2, safe_candidate_limit):
                            break

        candidates: List[Dict[str, Any]] = []
        for row in rows:
            record = self._enrich_record(self._row_to_record(row).to_dict())
            record["similarity_score"] = self._structure_similarity_score(probe_structure, record)
            candidates.append(record)

        candidates.sort(
            key=lambda item: (
                float(item.get("similarity_score") or 0.0),
                str(item.get("updated_at") or ""),
            ),
            reverse=True,
        )
        safe_limit = max(1, min(int(limit or 5), 30))
        return candidates[:safe_limit]

    def search_runs(
        self,
        *,
        filters: Optional[Dict[str, Any]] = None,
        query_text: Optional[str] = None,
        candidate_limit: int = 120,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        where: List[str] = []
        params: List[Any] = []
        payload = filters if isinstance(filters, dict) else {}

        formula = str(payload.get("formula") or "").strip()
        if formula:
            where.append("s.formula = ?")
            params.append(formula)

        scenario_id = str(payload.get("scenario_id") or "").strip()
        if scenario_id:
            where.append("r.scenario_id = ?")
            params.append(scenario_id)

        flowcode_id = str(payload.get("flowcode_id") or "").strip()
        if flowcode_id:
            where.append("r.flowcode_id = ?")
            params.append(flowcode_id)

        analyser_id = str(payload.get("analyser_id") or "").strip()
        if analyser_id:
            where.append("r.analyser_id = ?")
            params.append(analyser_id)

        workflow_kind = str(payload.get("workflow_kind") or "").strip()
        if workflow_kind:
            where.append("r.workflow_kind = ?")
            params.append(workflow_kind)

        xc_functional = str(payload.get("xc_functional") or "").strip()
        if xc_functional:
            where.append("r.xc_functional = ?")
            params.append(xc_functional)

        if payload.get("converged") is not None:
            where.append("r.converged = ?")
            params.append(_to_bool_flag(payload.get("converged")))

        if payload.get("is_metal") is not None:
            where.append("r.is_metal = ?")
            params.append(_to_bool_flag(payload.get("is_metal")))

        reliability = str(payload.get("reliability") or "").strip()
        if reliability:
            where.append("r.reliability = ?")
            params.append(reliability)

        min_gap = _safe_float(payload.get("min_band_gap_ev"))
        if min_gap is not None:
            where.append("r.band_gap_ev >= ?")
            params.append(min_gap)

        max_gap = _safe_float(payload.get("max_band_gap_ev"))
        if max_gap is not None:
            where.append("r.band_gap_ev <= ?")
            params.append(max_gap)

        sql = """
            SELECT
                r.*,
                s.formula,
                s.species_json,
                s.atom_count,
                s.volume,
                s.volume_per_atom
            FROM qe_runs r
            LEFT JOIN qe_structures s ON s.structure_id = r.structure_id
        """
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY r.updated_at DESC LIMIT ?"
        safe_candidate_limit = max(1, min(int(candidate_limit or 120), 300))
        safe_limit = max(1, min(int(limit or 20), 100))
        params.append(safe_candidate_limit)

        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(sql, tuple(params)).fetchall()
        enriched = [self._enrich_record(self._row_to_record(row).to_dict()) for row in rows]
        query = str(query_text or "").strip()
        if not query:
            return enriched[:safe_limit]

        lexical_weight = _safe_float(payload.get("lexical_weight"))
        vector_weight = _safe_float(payload.get("vector_weight"))
        quality_weight = _safe_float(payload.get("quality_weight"))
        recency_weight = _safe_float(payload.get("recency_weight"))
        lw = lexical_weight if lexical_weight is not None else 0.35
        vw = vector_weight if vector_weight is not None else 0.45
        qw = quality_weight if quality_weight is not None else 0.15
        rw = recency_weight if recency_weight is not None else 0.05

        total = lw + vw + qw + rw
        if total <= 0:
            lw, vw, qw, rw = 0.35, 0.45, 0.15, 0.05
            total = 1.0
        lw /= total
        vw /= total
        qw /= total
        rw /= total

        backend = self._vector_backend
        vector_scores: Dict[str, float] = {}
        vector_available = False
        if backend is not None:
            try:
                vector_scores = backend.query(query, limit=max(40, safe_candidate_limit))
                vector_available = True
            except Exception:
                vector_scores = {}
                vector_available = False

        effective_lw, effective_vw, effective_qw, effective_rw = lw, vw, qw, rw
        if not vector_available:
            fallback_total = lw + qw + rw
            if fallback_total > 0:
                effective_lw = lw / fallback_total
                effective_vw = 0.0
                effective_qw = qw / fallback_total
                effective_rw = rw / fallback_total

        max_updated = max(
            (str(item.get("updated_at") or "") for item in enriched),
            default="",
        )
        ranked: List[Dict[str, Any]] = []
        for item in enriched:
            record_id = str(item.get("record_id") or "")
            lexical_score = _token_overlap_score(query, str(item.get("search_text") or ""))
            vector_score = float(vector_scores.get(record_id) or 0.0)
            quality_score = _safe_float((item.get("quality") or {}).get("score")) or 0.0
            normalized_quality = max(0.0, min(quality_score / 100.0, 1.0))
            recency_score = 1.0 if str(item.get("updated_at") or "") == max_updated else 0.6
            hybrid_score = (
                effective_lw * lexical_score
                + effective_vw * vector_score
                + effective_qw * normalized_quality
                + effective_rw * recency_score
            )
            ranked_item = dict(item)
            ranked_item["search_rank"] = {
                "hybrid_score": round(hybrid_score, 6),
                "lexical_score": round(lexical_score, 6),
                "vector_score": round(vector_score, 6),
                "quality_score": round(normalized_quality, 6),
                "weights": {
                    "lexical": round(effective_lw, 4),
                    "vector": round(effective_vw, 4),
                    "quality": round(effective_qw, 4),
                    "recency": round(effective_rw, 4),
                },
            }
            ranked.append(ranked_item)

        ranked.sort(
            key=lambda item: (
                float((item.get("search_rank") or {}).get("hybrid_score") or 0.0),
                str(item.get("updated_at") or ""),
            ),
            reverse=True,
        )
        return ranked[:safe_limit]

    def build_insights(
        self,
        *,
        run_id: str,
        node_id: str,
        similar_limit: int = 5,
    ) -> Dict[str, Any]:
        current = self.get_run(run_id=run_id, node_id=node_id)
        if current is None:
            raise ValueError("reference run/node record does not exist.")

        similar = self.find_similar_runs(
            run_id=run_id,
            node_id=node_id,
            limit=similar_limit,
        )
        insights: List[str] = []
        actions: List[str] = []
        diagnostics: List[str] = []
        sensitivity: List[Dict[str, Any]] = []
        protocol: List[str] = []

        current_result = current.get("result") if isinstance(current.get("result"), dict) else {}
        current_calc = (
            current.get("calculation") if isinstance(current.get("calculation"), dict) else {}
        )
        current_quality = current.get("quality") if isinstance(current.get("quality"), dict) else {}
        current_structure = (
            current.get("structure") if isinstance(current.get("structure"), dict) else {}
        )

        converged_similar = [
            item
            for item in similar
            if isinstance(item.get("result"), dict) and item["result"].get("converged") is True
        ]
        high_rel_similar = [
            item
            for item in similar
            if isinstance(item.get("quality"), dict)
            and str(item["quality"].get("reliability") or "").lower() == "high"
        ]
        band_gaps = [
            _safe_float((item.get("result") or {}).get("band_gap_eV"))
            for item in high_rel_similar
        ]
        band_gaps = [value for value in band_gaps if value is not None]
        current_gap = _safe_float(current_result.get("band_gap_eV"))

        quality_score = _safe_float(current_quality.get("score")) or 0.0
        quality_grade = str(current_quality.get("grade") or "N/A")
        diagnostics.append(
            f"Quality score: {quality_score:.1f}/100 (grade={quality_grade}, warning_count={current_quality.get('warning_count')})."
        )

        ecut_candidates = [
            _safe_float((item.get("calculation") or {}).get("ecutwfc_Ry"))
            for item in converged_similar
        ]
        ecut_candidates = [value for value in ecut_candidates if value is not None]
        kgrid_candidates = [
            _coerce_kgrid((item.get("calculation") or {}).get("kgrid"))
            for item in converged_similar
        ]
        kgrid_candidates = [value for value in kgrid_candidates if isinstance(value, list)]
        if ecut_candidates:
            sensitivity.append(
                {
                    "parameter": "ecutwfc_Ry",
                    "current": _safe_float(current_calc.get("ecutwfc_Ry")),
                    "reference_min": min(ecut_candidates),
                    "reference_median": median(ecut_candidates),
                    "reference_max": max(ecut_candidates),
                    "sample_size": len(ecut_candidates),
                    "note": "cutoff sensitivity based on similar converged cases",
                }
            )
        if kgrid_candidates:
            density = [item[0] * item[1] * item[2] for item in kgrid_candidates]
            current_kgrid = _coerce_kgrid(current_calc.get("kgrid"))
            sensitivity.append(
                {
                    "parameter": "kgrid_density",
                    "current": (
                        current_kgrid[0] * current_kgrid[1] * current_kgrid[2]
                        if isinstance(current_kgrid, list)
                        else None
                    ),
                    "reference_min": min(density),
                    "reference_median": median(density),
                    "reference_max": max(density),
                    "sample_size": len(density),
                    "note": "k-point density sensitivity based on similar converged cases",
                }
            )

        if current_result.get("converged") is False:
            insights.append("The current calculation is not SCF-converged.")
            if converged_similar:
                reference = converged_similar[0]
                ref_calc = (
                    reference.get("calculation")
                    if isinstance(reference.get("calculation"), dict)
                    else {}
                )
                ref_kgrid = ref_calc.get("kgrid")
                ref_ecut = ref_calc.get("ecutwfc_Ry")
                actions.append(
                    "P1: Retry convergence using similar successful cases "
                    f"(recommended ecutwfc={ref_ecut}, kgrid={ref_kgrid})."
                )
            else:
                actions.append("P1: Retry convergence after adjusting mixing_beta, conv_thr, or electron_maxstep.")
            protocol.append("Prioritize SCF reconvergence: relax mixing parameters and inspect preconditioner settings.")

        reliability = str(current_quality.get("reliability") or "").lower()
        occupation_source = str(current_quality.get("occupation_source") or "").lower()
        if reliability in {"low", "medium"}:
            insights.append(
                "Band-gap reliability is limited "
                f"(reliability={reliability or 'unknown'}, source={occupation_source or 'unknown'})."
            )
            actions.append("P1: Reanalyze XML with occupations or rerun NSCF before reassessing the band gap.")
            protocol.append("Electronic validation: cross-check NSCF, high-symmetry k-path bands, and DOS/PDOS.")

        warning_count = int(current_quality.get("warning_count") or 0)
        if warning_count > 0:
            insights.append(f"Parser warnings are present: {warning_count}.")
            actions.append("P2: Check stdout/XML consistency and file-pair matching.")
            diagnostics.append("Input/output consistency warnings are present; resolve parser_warnings first.")

        if band_gaps:
            gap_min = min(band_gaps)
            gap_max = max(band_gaps)
            gap_median = median(band_gaps)
            insights.append(
                f"High-reliability similar-case band-gap range: {gap_min:.4g}~{gap_max:.4g} eV, median {gap_median:.4g} eV."
            )
            if current_gap is not None and (current_gap < gap_min or current_gap > gap_max):
                diagnostics.append(
                    "The current band gap is outside the high-reliability similar-case range; recheck k-point and cutoff convergence."
                )

        metal_votes = [
            (item.get("result") or {}).get("is_metal")
            for item in high_rel_similar
            if isinstance(item.get("result"), dict)
        ]
        metal_votes = [value for value in metal_votes if value is not None]
        if metal_votes:
            metal_ratio = sum(1 for value in metal_votes if value is True) / len(metal_votes)
            insights.append(
                "Metallic fraction among high-reliability similar cases: "
                f"{metal_ratio:.0%} ({sum(1 for value in metal_votes if value is True)}/{len(metal_votes)})."
            )
            current_metal = current_result.get("is_metal")
            if current_metal is not None:
                model_vote = metal_ratio >= 0.5
                if bool(current_metal) != bool(model_vote):
                    diagnostics.append(
                        "The metallic classification differs from the similar-case majority; check smearing and occupations."
                    )

        is_metal = current_result.get("is_metal")
        smearing = str(current_calc.get("smearing") or "").strip().lower()
        degauss = _safe_float(current_calc.get("degauss_Ry"))
        if is_metal is True and not smearing:
            diagnostics.append("The system appears metallic, but smearing is unset.")
            actions.append("P2: For metallic systems, run smearing and degauss scans.")
        if is_metal is False and degauss is not None and degauss > 0.03:
            diagnostics.append("degauss is relatively large for an insulating or semiconducting system.")
            actions.append("P2: Reduce degauss and reassess band-gap sensitivity.")

        ecutwfc = _safe_float(current_calc.get("ecutwfc_Ry"))
        ecutrho = _safe_float(current_calc.get("ecutrho_Ry"))
        if ecutwfc is not None and ecutwfc > 0 and ecutrho is not None:
            ratio = ecutrho / ecutwfc
            diagnostics.append(f"ecutrho/ecutwfc ratio={ratio:.2f}.")
            if ratio < 4.0:
                actions.append("P2: Increase ecutrho to at least 4x ecutwfc and check basis stability.")

        formula_sig = _build_formula_signature(
            current_structure.get("species") if isinstance(current_structure.get("species"), dict) else {},
            _safe_int(current_structure.get("atom_count")),
        )
        diagnostics.append(f"Structure signature: {formula_sig}")

        if not actions:
            suggested_ecut = _safe_float(current_calc.get("ecutwfc_Ry"))
            suggested_kgrid = current_calc.get("kgrid")
            actions.append(
                "P2: Keep the baseline settings but check k-grid and cutoff convergence "
                f"(current ecutwfc={suggested_ecut}, kgrid={suggested_kgrid})."
            )
        if not protocol:
            protocol.extend(
                [
                    "Baseline protocol: confirm SCF convergence -> NSCF/DOS -> band-path validation.",
                    "Convergence testing: run independent sweeps over ecutwfc/ecutrho, k-grid, and smearing.",
                ]
            )

        return {
            "current": current,
            "similar_runs": similar,
            "insights": insights[:8],
            "diagnostics": diagnostics[:10],
            "sensitivity_analysis": sensitivity[:6],
            "recommended_protocol": protocol[:6],
            "recommended_actions": actions[:6],
            "stats": {
                "similar_count": len(similar),
                "converged_similar_count": len(converged_similar),
                "high_reliability_similar_count": len(high_rel_similar),
                "high_reliability_band_gap_count": len(band_gaps),
            },
        }


class _PsycopgCompatCursorResult:
    def __init__(self, cursor: Any) -> None:
        self._cursor = cursor

    def fetchone(self) -> Optional[Dict[str, Any]]:
        row = self._cursor.fetchone()
        if row is None:
            return None
        return dict(row)

    def fetchall(self) -> List[Dict[str, Any]]:
        return [dict(row) for row in (self._cursor.fetchall() or [])]


class _PsycopgCompatConnection:
    def __init__(self, dsn: str, schema: str) -> None:
        if not _HAS_PSYCOPG2 or psycopg2 is None or RealDictCursor is None:
            raise RuntimeError("psycopg2 is not installed.")
        self._dsn = dsn
        self._schema = schema
        self._conn: Optional[Any] = None

    @staticmethod
    def _translate_sql(statement: str) -> str:
        return str(statement or "").replace("?", "%s")

    def __enter__(self) -> "_PsycopgCompatConnection":
        self._conn = psycopg2.connect(self._dsn, cursor_factory=RealDictCursor)
        with self._conn.cursor() as cur:
            cur.execute(f'SET search_path TO "{self._schema}"')
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._conn is None:
            return
        try:
            if exc_type is None:
                self._conn.commit()
            else:
                self._conn.rollback()
        finally:
            self._conn.close()
            self._conn = None

    def cursor(self) -> Any:
        if self._conn is None:
            raise RuntimeError("postgres connection is not open")
        return self._conn.cursor()

    def execute(
        self,
        statement: str,
        params: Optional[Sequence[Any]] = None,
    ) -> _PsycopgCompatCursorResult:
        cursor = self.cursor()
        cursor.execute(self._translate_sql(statement), tuple(params or ()))
        return _PsycopgCompatCursorResult(cursor)

    def executescript(self, script: str) -> None:
        for statement in _split_sql_script(script):
            if not statement:
                continue
            with self.cursor() as cur:
                cur.execute(statement)

    def commit(self) -> None:
        if self._conn is not None:
            self._conn.commit()


class PostgresQeKnowledgeStore(SqliteQeKnowledgeStore):
    def __init__(
        self,
        dsn: str,
        *,
        schema: str,
        vector_anchor_path: Optional[str] = None,
    ) -> None:
        schema_text = str(schema or "").strip() or "scenario"
        if not _is_valid_sql_identifier(schema_text):
            raise ValueError(f"Invalid PostgreSQL schema name: {schema_text}")
        self.dsn = str(dsn or "").strip()
        if not self.dsn:
            raise ValueError("QE knowledge PostgreSQL DSN is required.")
        self.schema = schema_text
        anchor = (
            str(vector_anchor_path or "").strip()
            or f".qe_knowledge_{self.schema}.postgres"
        )
        self.db_path = Path(anchor)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._vector_enabled = self._resolve_bool_env("QE_KNOWLEDGE_VECTOR_ENABLED", True)
        self._vector_backend = self._build_vector_backend()
        self._ensure_schema()

    def _connect(self) -> _PsycopgCompatConnection:
        return _PsycopgCompatConnection(self.dsn, self.schema)

    def _ensure_schema(self) -> None:
        create_schema_sql = f'CREATE SCHEMA IF NOT EXISTS "{self.schema}"'
        create_table_script = """
            CREATE TABLE IF NOT EXISTS qe_structures (
                structure_id TEXT PRIMARY KEY,
                formula TEXT NOT NULL,
                species_json TEXT NOT NULL,
                atom_count INTEGER,
                volume DOUBLE PRECISION,
                volume_per_atom DOUBLE PRECISION,
                signature_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS qe_runs (
                record_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                node_id TEXT NOT NULL,
                session_id TEXT,
                username TEXT,
                scenario_id TEXT,
                flowcode_id TEXT,
                analyser_id TEXT,
                workflow_kind TEXT,
                workflow_module_id TEXT,
                workflow_node_id TEXT,
                workflow_node_name TEXT,
                workflow_context_json TEXT NOT NULL DEFAULT '{}',
                structure_id TEXT,
                calculation_type TEXT,
                xc_functional TEXT,
                kgrid_json TEXT,
                ecutwfc_ry DOUBLE PRECISION,
                ecutrho_ry DOUBLE PRECISION,
                smearing TEXT,
                degauss_ry DOUBLE PRECISION,
                converged INTEGER,
                iterations INTEGER,
                total_energy_ry DOUBLE PRECISION,
                fermi_energy_ev DOUBLE PRECISION,
                band_gap_ev DOUBLE PRECISION,
                is_metal INTEGER,
                gap_type TEXT,
                reliability TEXT,
                occupation_source TEXT,
                warning_count INTEGER NOT NULL DEFAULT 0,
                parser_warnings_json TEXT NOT NULL DEFAULT '[]',
                summary_json TEXT NOT NULL,
                llm_summary_json TEXT,
                summary_metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(run_id, node_id),
                FOREIGN KEY(structure_id) REFERENCES qe_structures(structure_id)
            );
            CREATE INDEX IF NOT EXISTS idx_qe_runs_structure_id
                ON qe_runs(structure_id);
            CREATE INDEX IF NOT EXISTS idx_qe_runs_formula_lookup
                ON qe_structures(formula, volume_per_atom);
            CREATE INDEX IF NOT EXISTS idx_qe_runs_quality
                ON qe_runs(converged, reliability, warning_count);
            CREATE INDEX IF NOT EXISTS idx_qe_runs_band_gap
                ON qe_runs(is_metal, band_gap_ev);
            CREATE INDEX IF NOT EXISTS idx_qe_runs_updated_at
                ON qe_runs(updated_at);
            CREATE INDEX IF NOT EXISTS idx_qe_runs_scenario
                ON qe_runs(scenario_id, workflow_kind, updated_at);
            CREATE INDEX IF NOT EXISTS idx_qe_runs_flowcode
                ON qe_runs(flowcode_id, updated_at);
            CREATE INDEX IF NOT EXISTS idx_qe_runs_analyser
                ON qe_runs(analyser_id, updated_at);
        """
        required_columns = {
            "scenario_id": "TEXT",
            "flowcode_id": "TEXT",
            "analyser_id": "TEXT",
            "workflow_kind": "TEXT",
            "workflow_module_id": "TEXT",
            "workflow_node_id": "TEXT",
            "workflow_node_name": "TEXT",
            "workflow_context_json": "TEXT NOT NULL DEFAULT '{}'",
        }
        with self._lock:
            with psycopg2.connect(self.dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(create_schema_sql)
                    cur.execute(f'SET search_path TO "{self.schema}"')
                    for statement in _split_sql_script(create_table_script):
                        if not statement:
                            continue
                        cur.execute(statement)
                    cur.execute(
                        """
                        SELECT column_name
                        FROM information_schema.columns
                        WHERE table_schema = %s AND table_name = 'qe_runs'
                        """,
                        (self.schema,),
                    )
                    existing_columns = {
                        str(row[0])
                        for row in (cur.fetchall() or [])
                    }
                    for column_name, column_spec in required_columns.items():
                        if column_name in existing_columns:
                            continue
                        cur.execute(
                            f"ALTER TABLE qe_runs ADD COLUMN {column_name} {column_spec}"
                        )
                conn.commit()


def build_qe_knowledge_store(
    db_path: Optional[str] = None,
) -> SqliteQeKnowledgeStore:
    backend = str(os.getenv("QE_KNOWLEDGE_STORE_BACKEND") or "sqlite").strip().lower()
    if backend in {"postgres", "postgresql"}:
        if not _HAS_PSYCOPG2:
            raise RuntimeError("QE knowledge postgres backend requires psycopg2.")
        dsn = (
            str(os.getenv("QE_KNOWLEDGE_DB_DSN") or "").strip()
            or str(os.getenv("SCENARIO_DB_DSN") or "").strip()
            or str(config.scenario_db_dsn or "").strip()
        )
        if not dsn:
            raise RuntimeError("QE_KNOWLEDGE_DB_DSN or SCENARIO_DB_DSN is required.")
        schema = (
            str(os.getenv("QE_KNOWLEDGE_DB_SCHEMA") or "").strip()
            or str(os.getenv("SCENARIO_DB_SCHEMA") or "").strip()
            or str(config.scenario_db_schema or "").strip()
            or "scenario"
        )
        anchor = (
            db_path
            or str(os.getenv("QE_KNOWLEDGE_DB_PATH") or "").strip()
            or f".qe_knowledge_{schema}.postgres"
        )
        return PostgresQeKnowledgeStore(
            dsn,
            schema=schema,
            vector_anchor_path=anchor,
        )

    default_path = "qe_knowledge.db"
    resolved = db_path or str(os.getenv("QE_KNOWLEDGE_DB_PATH") or "").strip() or default_path
    return SqliteQeKnowledgeStore(resolved)
