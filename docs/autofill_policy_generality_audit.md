# Autofill Policy Generality Audit

This audit covers the released policy kernel, schema/field registry, and strict
TiO2 evaluation path. The kernel contains no formula-, element-, or
material-name branch. Approval is based on target-declared method identity,
scientific objective, quantitative accuracy evidence, convergence state,
reduced composition, and explicit structural/workflow metadata.

## Corrections and removals

- Corrected numerical parsing so tolerance comparisons execute and reject
  non-finite values.
- Removed global cutoff-ratio, warning-count, and primitive-volume-ratio
  approval boundaries. Cutoff ratio and untyped warning count are reported
  values; only an explicitly typed fatal warning is a hard warning failure.
- Removed a legacy band-gap reliability label from universal hard rejection.
- Replaced fixed workflow weights with exact shared-identifier decisions and a
  match-coverage fraction used only for ordering otherwise eligible records.
- Generalized integer cell multiplicity instead of special-casing a twofold
  primitive/conventional ratio.
- Removed broad `scf -> total_energy` and `relax -> forces` aliases because a
  workflow label is not property-specific convergence evidence.
- Required finite, nonnegative objective-specific tolerance evidence and a
  positive integer source mesh.
- Removed evaluator behavior that allowed an incompatible higher-similarity
  record to veto a separately compatible candidate.

## Strict invariants

1. A source must be parsed as converged and have no explicitly typed fatal
   warning.
2. The target declares the method. Exact comparison covers target-declared
   code, XC, per-species pseudopotential SHA-256, spin/SOC, isolation, charge,
   vdW, Hubbard, and hybrid settings.
3. Numerical fields require the same currently supported objective
   (`total_energy`, `forces`, or `phonons`) and verified source evidence no
   looser than the requested objective-specific tolerance.
4. Missing strict metadata masks fields or causes abstention; it is not filled
   by material identity or retrieval similarity.
5. Reduced species counts provide the formula gate. Known integer cell
   multiplicity masks the representation-derived mesh; an unresolved relation
   also masks workflow-sensitive fields.
6. A reciprocal-spacing-derived mesh is labeled as an initial value requiring
   target-side convergence confirmation.

## Remaining limitations

- The structure-retrieval scorer contains held-out-benchmark descriptor
  coefficients. They rank candidates and cannot override the strict gates, but
  they are not a universal crystal-similarity calibration.
- Explicit space-group mismatch, or missing comparable symmetry metadata, is
  handled conservatively. Broader support for symmetry-lowered structures needs
  an explicit atom/lattice mapping rather than another global volume cutoff.
- Accuracy tier names are convenience metadata and do not replace the required
  quantitative tolerance in strict mode.
- The 52-case TiO2 matrix is a controlled policy-unit evaluation. Real-QE Si,
  Al, MgO, MoS2, and TiO2 calculations supply separate material-level evidence;
  neither layer establishes universal deployment safety.

## Admission rule for future policy additions

New rules must be independent of material identity, tied to target-declared
semantics or a physical representation transform, conservative under missing
metadata, covered by positive/rerank/abstention tests, and supported by real
calculations when they make a numerical-transfer claim.
