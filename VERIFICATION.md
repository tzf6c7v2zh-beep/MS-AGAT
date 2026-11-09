# Release verification — 2026-11-09

Executed during this packaging session:

- All 10 offline unit tests passed: 7 supplied model tests plus 3 release tests covering review decisions/hash integrity, broken-image detection and batch-independent validation CE.
- Real CleanVision 0.3.7 executed on eight synthetic crops: four constant-white crops flagged pending; four random-texture crops kept by default. No automatic deletion occurred.
- Nine published split manifests passed hash/count/class/overlap auditing.
- Python syntax/compilation checks passed.

Local tests used Python 3.13.3, torch 2.7.1+cu118, torchvision 0.22.1+cu118, NumPy 2.2.6, scikit-learn 1.7.0 and Pillow 11.2.1. CleanVision 0.3.7 was installed into a workspace-only test directory. The pinned target environment (including Pillow 10.2.0) was not freshly installed or tested as a whole. No global Python package was changed.

Not verified: complete benchmark training/accuracy, real pretrained detector execution, historical per-crop review equivalence, exact historical checkpoint compatibility, GPU performance or remote GitHub CI. Earlier supplied verification claims are archived separately in docs/SUPPLIED_VERIFICATION.md.
