`project_basis` projects N-D arrays onto centered linear basis vectors while preserving floating dtype and mapping trailing-axis rows with any non-finite value to `NaN`.
`leave_one_out_stability` and `split_half_stability` run leave-one-group-out and random split-half refits and summarize component stability, with optional alignment of both split halves to a shared reference basis.
`window_mask` selects time points inside an inclusive `(tmin, tmax)` window with an optional boundary tolerance `tol`.
`get_git_revision_hash` and `get_environment_info` accept `short` / `short_hash` to return full 40-character commit hashes, and `get_environment_info` reports tracked-file uncommitted changes under `git_dirty`.
