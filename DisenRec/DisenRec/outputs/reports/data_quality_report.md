# Data Quality Report (Phase 3)

> No raw audio files present in this environment (Issue I); audio-level checks (corruption, duration, sample rate, channels, clipping, silence, DC offset) were not run -- there is no audio to check. This report covers only the tabular Echo Nest feature data.

- **n_rows_after_feature_pipeline_cleaning**: 4802
- **ENGINEERING_CHECK_nan_count**: 0
- **ENGINEERING_CHECK_inf_count**: 0
- **RESEARCH_REQUIREMENT_duplicate_track_ids**: 0

## Per-feature

- **acousticness**: {'min': 9.491e-07, 'max': 0.9957964501, 'mean': 0.48705999919643894, 'std': 0.36810126573245855, 'ENGINEERING_CHECK_outliers_beyond_4.0std': 0}
- **danceability**: {'min': 0.051307487, 'max': 0.9618706942, 'mean': 0.43655566059181594, 'std': 0.18348255708203978, 'ENGINEERING_CHECK_outliers_beyond_4.0std': 0}
- **energy**: {'min': 0.000278548, 'max': 0.999767599, 'mean': 0.6251262115613285, 'std': 0.24402527044982414, 'ENGINEERING_CHECK_outliers_beyond_4.0std': 0}
- **instrumentalness**: {'min': 0.0, 'max': 0.9931342795, 'mean': 0.6040961494866306, 'std': 0.37644799044232474, 'ENGINEERING_CHECK_outliers_beyond_4.0std': 0}
- **liveness**: {'min': 0.0252973415, 'max': 0.9713922939, 'mean': 0.18799735806332776, 'std': 0.15054623413291585, 'ENGINEERING_CHECK_outliers_beyond_4.0std': 45}
- **speechiness**: {'min': 0.0232337297, 'max': 0.9661774074, 'mean': 0.10487721352194919, 'std': 0.14591916261143903, 'ENGINEERING_CHECK_outliers_beyond_4.0std': 67}
- **tempo**: {'min': 29.093, 'max': 250.059, 'mean': 126.68794377342772, 'std': 33.99893204038133, 'ENGINEERING_CHECK_outliers_beyond_4.0std': 0}
- **valence**: {'min': 0.0143921742, 'max': 0.9836492001, 'mean': 0.45341338699214906, 'std': 0.26660410278432256, 'ENGINEERING_CHECK_outliers_beyond_4.0std': 0}
