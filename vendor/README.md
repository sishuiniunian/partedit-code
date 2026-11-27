# Vendored DiffSynth source

`DiffSynth-Studio/` contains the Python library copied from the original project,
its Apache-2.0 LICENSE, packaging metadata, README, and the FLUX training helper.
Unrelated examples and documentation were omitted. No installed `diffsynth`
package or original server path is required at runtime.

The original source snapshot identifiers are in `provenance/source_fingerprints.json`.
The copied library is pinned by the manifest in `provenance/vendor_manifest.json`.
Upgrades must be explicit and revalidated with the adapter and metric checks.
