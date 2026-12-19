# SignalBench release checklist

Use this checklist for each public release. Do not publish a release until the required CI and packaging checks pass.

- [ ] Update package/API version and changelog.
- [ ] Run the complete test suite on supported Python versions.
- [ ] Run cross-platform checks on Linux, Windows and macOS.
- [ ] Build source distribution and wheel; install the wheel into a clean target.
- [ ] Run CLI smoke tests and the documented end-to-end demonstration.
- [ ] Review privacy controls, request limits and known API exposure risks.
- [ ] Verify synthetic fixtures are labelled and all claims match measured evidence.
- [ ] Run the manual performance workflow on a documented target laptop; attach raw output.
- [ ] Review open issues, breaking changes and migration notes.
- [ ] Push a version tag only after merge; the Release workflow builds and publishes the assets.
- [ ] Publish notes describing changes, tests, limitations and unresolved issues.
- [ ] Invite technical review without implying external endorsement or adoption.
