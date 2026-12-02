# Update 2026-12-02

- Included the final Macro-F1 aggregation and display-rounding check.

- Integrated the standalone standalone training YAML, strict launcher and documentation.
- Added supplementary protocol/results files, current Table A1 F1 values, and resource index.
- Updated README navigation and documented the recommended software environment.
- No model architecture, loss, optimizer or underlying training/evaluation implementation changes.

# Release preparation

- Added explicit CleanVision/Pillow crop screening and human-review manifest workflow.
- Connected reviewed crops to semantic filtering and recorded stage counts/checksum.
- Fixed validation CE aggregation and existing-run overwrite protection.
- Fixed imported split metadata and included exact experimental split lists.
- Added GitHub documentation, ignore rules, manifest audit, offline CI and three regression tests.
- Preserved model architecture and training objective. Validation tie-breaker behavior changed as documented.
