# SWANe configuration and preferences

Read this reference for global or subject settings, preference metadata, presets, validation, dependency gates, preference-specific UI, setup wizard behavior, persisted compatibility, or secrets.

## Contents

- [Configuration scopes](#configuration-scopes)
- [Schema and catalogs](#schema-and-catalogs)
- [Load, validation, reset, and persistence](#load-validation-reset-and-persistence)
- [Preference requirements and runtime enforcement](#preference-requirements-and-runtime-enforcement)
- [Preference UI and wizard ownership](#preference-ui-and-wizard-ownership)
- [Secrets](#secrets)
- [Adding or changing a preference](#adding-or-changing-a-preference)
- [Verification](#verification)

## Configuration scopes

- `ConfigManager()` creates the global configuration. By default it persists to `~/.SWANe`; tests may supply `global_base_folder` to isolate it.
- `ConfigManager(subject_folder=...)` creates subject configuration at `<subject_folder>/.config`.
- Global configuration owns `GLOBAL_PREFERENCES` and the global copies of workflow defaults. Subject configuration owns per-subject `WF_PREFERENCES`, applies the selected `DEFAULT_WF` preset, and retains version/reset compatibility fields under the main category.
- Treat global and subject configuration as different scopes. Never write a subject-specific analysis choice into the global catalog or a machine-wide capability into a subject file without an explicit design change.
- Be aware that current subject-default initialization creates a global `ConfigManager` to copy workflow defaults. Avoid introducing recursive construction or unexpected writes around this lifecycle.

## Schema and catalogs

- Treat `PreferenceEntry` as the declarative schema for loading, validation, UI generation, and behavior.
- Define machine/application-wide entries in `GLOBAL_PREFERENCES`, analysis-specific entries in `WF_PREFERENCES`, and workflow-type presets in `DEFAULT_WF`.
- Use `GlobalPrefCategoryList`, `DataInputList`, and the enums in `config_enums.py` as typed identifiers. Persist enum member names, not display labels.
- Preserve category names, preference keys, and enum member names once released. They are serialized contracts; rename only with a migration or explicit compatibility fallback.
- Keep the default in the correct type expected by `PreferenceEntry` and `ConfigManager`; enums are serialized through `.name`, while other values are stored as strings.

Use `PreferenceEntry` metadata rather than ad hoc UI/runtime checks:

- `input_type`, `value_enum`, `default`, `range`, `decimals`, `special_value_text`, and `suffix` define value semantics.
- `label`, `tooltip`, `informative_text`, `box_text`, `hidden`, and `section` define presentation metadata.
- `dependency` and `resource` bind availability to `DependencyManager` or `ResourceManager` callables.
- `pref_requirement` and `input_requirement` define cross-preference and input prerequisites.
- `option_dependency`, `option_pref_requirement`, and their tooltips gate individual enum options.
- `restart`, `validate_on_change`, and `default_at_startup` define lifecycle behavior.

## Load, validation, reset, and persistence

`ConfigManager` follows this lifecycle:

1. Resolve global (`~/.SWANe` or test override) versus subject (`.config`) scope.
2. Load schema defaults into `_section_defaults` and the in-memory `ConfigParser`.
3. Discard the existing file (global or subject alike) when its `main.last_swane_version` is missing, unreadable or older than `PREF_RESET_BEFORE_VERSION` (`preference_list.py`); a file from that version or later is always kept.
4. Read an existing file when it remains compatible.
5. Reassign known values through `set` so `validate_type` normalizes them; restore `default_at_startup` values instead of the persisted value.
6. Update version metadata and save.

- `ConfigManager` disables configparser interpolation (`interpolation=None`): every value, a `%` included, is stored and read verbatim. Never escape `%` or rely on `%(name)s` substitution.
- Use `getboolean_safe`, `getint_safe`, `getfloat_safe`, and `getenum_safe` for typed reads. Keep invalid-value fallback behavior covered by tests.
- Use `ConfigManager.set` or section assignment compatible with the existing schema. Do not bypass normalization for user-editable values.
- Preserve unknown-version/reset behavior deliberately. Raising `PREF_RESET_BEFORE_VERSION` discards user choices across every category, subject analysis parameters included; prefer a migration (e.g. `RENAMED_PREFERENCES`) and never set it above `__version__` (every start would reset). The old `force_pref_reset` option is no longer read and is dropped from files at load.
- Use `reset_to_defaults` only for the intended scope and preserve the confirmation flow in `PreferencesWindow`/`SubjectTab`.
- Treat `set_workflow_option` as a subject-only preset application. Keep `DEFAULT_WF` complete and coherent for every supported `WorkflowTypes` member.
- Save only after a coherent set of changes; avoid exposing partially updated dependent values to runtime consumers.

## Preference requirements and runtime enforcement

- Treat UI disablement as guidance, not the sole enforcement layer.
- `PreferencesWindow` hides (does not uncheck) a subject boolean whose requirement is a global preference or an unloaded input series, so its stored value, possibly `true`, is kept: its runtime consumer must re-check that gate. `swane/tests/nipype_pipeline/test_hidden_pref_runtime_gates.py` lists every such boolean and fails when a new one has no runtime gate test.
- `PreferencesWindow` evaluates external dependencies, resources, cross-preference requirements, input requirements, and option-level requirements for presentation.
- `ConfigManager.check_dependencies` sanitizes subject workflow choices when dependencies or resources are unavailable and, on the global config, turns off (and saves) every global boolean preference whose `dependency` is unmet (e.g. `optional_series.fmri_resting_state` without FSL, `synth.reconall` without Synth recon-all) and resets any enum preference (e.g. the Synth-tools engines) whose selected option's `option_dependency` or `option_pref_requirement` (e.g. a minimum `ram_gb`) is unmet — to the default if available, otherwise to the first available option; with no available option an unmet dependency still resets to the default, while an unmet requirement leaves it unchanged. Global booleans whose `pref_requirement` is unmet (e.g. `synth.reconall` below its RAM) are turned off too. Requirements on global preferences are checked for a subject config only when the global config is passed (`Subject.create_config` does). `MainWindow.edit_config` re-runs the check on the global and open subject configs after the Global Preferences are saved (and resets the generated workflows); `MainWindow.start_preference_wizard` resets the generated workflows when the wizard opens and re-runs the check on the open subject configs when it closes (the wizard picks the global engines and defaults within its own ram_gb), and `PreferenceUIEntry.disable_combo_option` moves a disabled selection with the same default-then-first-enabled rule. A shell without FSL/FreeSurfer sourced therefore persistently disables those booleans. Keep this runtime enforcement aligned with the catalog metadata.
- `swane/config/dependency_policy.py` holds the build-time `FSL_MANDATORY` flag. True: `Subject.can_generate_workflow` requires FSL, the home tab lists it as mandatory, and `default_engines` makes the FSL tools the default deskull/tractography/segmentation/fMRI engines (registration stays ANTs). False: FSL is a recommended dependency and the FSL-free engines are the defaults. Consumers read `dependency_policy.FSL_MANDATORY` at call time so tests can monkeypatch it; the preference defaults are fixed at import time.
- Ensure requirement callables exist on the declared owner and return the expected boolean contract.
- When one preference changes another preference's availability, connect the UI update and verify the persisted result remains valid after reload.
- For `validate_on_change`, preserve the `<key>_validation` companion flag and mark it when the user changes the field. Trace the worker or dependency check that consumes it.
- Optional-series preferences are derived from optional `DataInputList` entries. Adding an optional input can create a new global toggle automatically; verify its default and downstream behavior.

## Preference UI and wizard ownership

- Keep preference-specific widgets and interactions under this reference, even though their files live in `swane/ui/`.
- `PreferencesWindow` selects global or subject catalogs, builds rows, evaluates requirements, saves only changed entries, and returns a restart/reset result to its caller.
- `PreferenceUIEntry` maps `InputTypes` to Qt widgets, loads typed values, applies ranges and enum data, tracks changes, encrypts password fields, and marks restart-required edits.
- `PreferenceWizardWindow` owns first-run choices and applies performance profiles, GPU/Synth settings, working folders, and workflow defaults through `ConfigManager`; every run (first start or Menu → Configuration Wizard) proposes the recommendations for this computer, ignoring the current configuration.
- The `performance.cuda` preference (persisted key kept, labelled "Enable GPU acceleration") means GPU, with CUDA or with fsl-metal. `ResourceManager.is_gpu_supported` (NVIDIA GPU, or any native Apple Silicon process) gates the preference; `is_gpu_usable` (NVIDIA GPU, or every fsl-metal tool found by `swane/utils/fsl_metal.py`) gates the wizard page and what `MainWorkflow` propagates to the DTI `cuda` value, so Apple Silicon without the tools runs on the CPU with all the configured cores.
- `ram_gb` and `max_subj_cpu` are limits of each subject tab, whatever `max_subj` (the subject tab limit): nothing splits them among the tabs, and running several tabs within the computer is the user's choice. `ConfigManager.get_resource_profile_values` returns the whole profile share (`get_resource_budget`), and the wizard writes `max_subj` on its own. The `ram_gb` range minimum is `ResourceManager.MINIMUM_SUBJECT_RAM` (5 GB, or the total RAM if lower; the maximum is raised to it on small computers): nipype aborts the whole subject workflow when one node reserves more than `ram_gb`, and the nodes without a `ram_gb` requirement reserve up to 5 GB. The profiles and the `ram_gb` default never go below it; `tests/nipype_pipeline/matrix/test_ram_floor.py` fails when an ungated node reserves more.
- Avoid duplicating preference validation in ad hoc dialogs. Extend `PreferenceEntry` metadata and the shared generators when a new input type or requirement is broadly useful.
- Keep display labels separate from persisted values. Enum UI labels come from `.value`, while storage and comparisons use `.name`.
- Update user-facing text through `strings.py` and preserve restart behavior for settings that cannot be applied safely at runtime.

## Secrets

- Treat stored mail passwords as secrets even though they live in the configuration file rather than source control.
- `PreferenceUIEntry` encrypts password text when editing finishes; `ConfigManager.get_mail_manager` and the mail-test flow decrypt only at the point of use.
- Never log, display, commit, include in fixtures, or return decrypted values in diagnostics.
- The current encryption key is derived from machine identity. Do not assume an encrypted configuration is portable to another machine; handle decryption/migration failures explicitly when changing this behavior.
- Do not replace this mechanism or change ciphertext format as a side effect of unrelated preference work.

## Adding or changing a preference

1. Choose global versus subject/workflow scope and the stable category/key.
2. Add or reuse the required enum/category identifier.
3. Define `PreferenceEntry` metadata and a type-correct default in the proper catalog.
4. Update `DEFAULT_WF` if the preference participates in workflow presets.
5. Trace load, normalization, version/reset, and persisted compatibility.
6. Trace preference UI rendering, requirements, validation flags, restart behavior, and wizard defaults.
7. Trace every runtime consumer in `MainWorkflow`, workflow factories, `Subject`, `SubjectTab`, workers, and utilities.
8. Add focused tests for defaults, persistence, invalid values, reset/upgrade, dependencies, and runtime consumption.
9. Update README/wiki when the option is user-visible or changes resource/tool requirements.

## Verification

- Isolate global configuration with `global_base_folder`; never run preference tests against the user's real `~/.SWANe`.
- Use a disposable subject folder for `.config` tests and verify its resolved path before cleanup.
- Cover global default, persistence, invalid-value, reset, and version behavior in `swane/tests/config/` (e.g. `test_config_manager.py`, `test_preferences.py`).
- Add subject-level tests for workflow defaults, preset application, dependency sanitation, and optional-series behavior.
- Use `pytest-qt` for widget type, enum label/name mapping, range, enable/disable, validation-flag, restart, save, reset, and secret-display behavior.
- Verify at least one real runtime consumer so a catalog-only change cannot pass while the analysis ignores the preference.
- Inspect generated configuration without exposing secrets and confirm unrelated persisted values survive reload or upgrade.
