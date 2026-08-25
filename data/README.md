# data — Synchronized capture bundles

**Contents of this directory are gitignored** (see repo `.gitignore`). Recordings can be
large and contain sensitive biometric/video data — do not commit them.

Bundles are produced by `tools/capture_rig` and consumed by `ml/`. See
`tools/README.md` for the bundle layout.

## Privacy note

Video + biometric data is sensitive. Keep captures local, anonymize subject IDs in
`meta.json`, and get consent from anyone recorded. Define retention explicitly before
collecting at any scale.
