# Dataset Audit (Phase 2)

Measured directly from files on disk; see `dataset_audit.json` for full numbers.

- **DOCUMENTED_expected_scale**: pitch script claims >106,000 songs across 161 genres
- **mp3_file_count**: 0
- **mp3_note**: 0 expected: fma_small audio was measured earlier in this project's history but is not present in this environment now (Issue I); not re-assumed here.
- **track_metadata_rows**: 17734
- **echonest_rows**: 13129
- **track_metadata_duplicate_track_id_rows**: 0
- **echonest_duplicate_track_id_rows**: 0
- **metadata_and_echonest_overlap_tracks**: 4802
- **mp3_and_metadata_and_echonest_overlap_tracks**: 0
- **genre_distribution_in_overlap**: {'Rock': 3892, 'Hip-Hop': 910}
- **rows_missing_one_or_more_features**: 0
- **rows_missing_genre_label**: 0
- **final_clean_catalog_size**: 4802
- **feature_ranges**: {'acousticness': {'min': 9.491e-07, 'max': 0.9957964501, 'mean': 0.48705999919643894, 'std': 0.3681395996316234}, 'danceability': {'min': 0.051307487, 'max': 0.9618706942, 'mean': 0.43655566059181594, 'std': 0.18350166487246722}, 'energy': {'min': 0.000278548, 'max': 0.999767599, 'mean': 0.6251262115613285, 'std': 0.24405068313101252}, 'instrumentalness': {'min': 0.0, 'max': 0.9931342795, 'mean': 0.6040961494866306, 'std': 0.3764871935656221}, 'liveness': {'min': 0.0252973415, 'max': 0.9713922939, 'mean': 0.18799735806332776, 'std': 0.15056191194958246}, 'speechiness': {'min': 0.0232337297, 'max': 0.9661774074, 'mean': 0.10487721352194919, 'std': 0.14593435856697218}, 'tempo': {'min': 29.093, 'max': 250.059, 'mean': 126.68794377342772, 'std': 34.002472673771855}, 'valence': {'min': 0.0143921742, 'max': 0.9836492001, 'mean': 0.45341338699214906, 'std': 0.26663186681488826}}
