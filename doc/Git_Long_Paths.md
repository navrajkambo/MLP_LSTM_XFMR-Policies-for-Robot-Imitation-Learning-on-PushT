# Git and long Windows paths

**Current status:** long-path support is now enabled (`core.longpaths=true`) in this PushT clone, verified during the final report update. Retry your normal Git add operation. No result files were renamed or deleted.

The result filenames themselves are short, but nested cache paths reach 283 characters. Git's `core.longpaths` setting was not enabled when checked. Run this in your own PowerShell terminal to enable long-path handling for the PushT submodule:

```powershell
git -C "C:\Users\nkambo\Documents\Github\EECE568_26-27\MLP_LSTM_XFMR-Policies-for-Robot-Imitation-Learning-on-PushT" config --local core.longpaths true
```

Then retry your normal add/commit operation. This changes a local Git setting, not filenames, checkpoints or evaluation contents. It is not automatically shared with the other computer; enable it in that computer's clone too if needed.

The setting could not be changed by the assistant because the actual Git directory is under the parent repository's read-only `.git/modules` area in this workspace. No Git configuration was modified, no files were staged or unstaged, and no raw result files were deleted or renamed.

The report and its portable Overleaf ZIP use short paths under `doc/report`, with CSV/protocol copies under `data/`. You can commit the report package independently of the deep per-episode trajectory caches. The original full caches are retained in place.
