# Camera provenance and active contract

The original camera geometry was adapted from InstinctMJ contributors:

- `src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py`
- `src/instinct_mj/sensors/grouped_ray_caster/grouped_ray_caster_camera.py`
- `src/instinct_mj/sensors/grouped_ray_caster/grouped_ray_caster.py`

The current depth processing and installation/history semantics follow the G1
`optical_z_maxcrop18_reset_v2` profile in the local P-BFM project:

- `pbfm/configs/depth_contract.json`
- `pbfm/perception/instinct_direct_depth.py`
- `pbfm/perception/depth_camera.py`

Attribution: InstinctMJ project contributors and P-BFM project contributors.
Both source repositories supply the Creative Commons Attribution-NonCommercial
4.0 International license, included as `INSTINCTMJ_LICENSE` and `PBFM_LICENSE`.
This adapter is independently integrated into the local MJLab task and does not
import either source project at runtime.

The camera composes the full torso pose and nominal mount. Per-episode errors
are sampled in camera_link coordinates: translation +/-0.01 m per axis and
roll/pitch/yaw +/-2/10/2 degrees. Evaluation disables installation errors.
The ray range accounts for oblique rays; the optical-Z range remains 0..2.5 m.
Near hits are retained. Geometry groups (0,2,5) include the parent body.

Processing replaces invalid values with maximum depth and clamps before
cropping 36x64 to 18x32, then applies a reflect-padded 3x3 Gaussian (sigma=1),
normalizes and rounds to uint8. No image augmentation is applied in this profile.
A 37-frame byte ring provides ages [35,30,25,20,15,10,5,0] plus an inclusive,
per-episode integer delay sampled from [0,1]. Reset backfills the new frame.

The eight frames enter CReF as CNN channels, retaining its spatial attention and
recurrent policy. P-BFM's per-frame CNN/GRU encoder is not ported. PPO storage
preserves uint8; the encoder divides by 255, then applies CReF centering.
ONNX takes normalized float32 depth and records this input encoding in metadata.
