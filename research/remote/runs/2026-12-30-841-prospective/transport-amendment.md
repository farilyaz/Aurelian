# Transport amendment

The first attempt terminated with a connection reset after saving three accepted crops. It produced no final result report. Models, seed, primary metric, exclusion policy, maximum candidate index and accepted-crop count remain as frozen in commit 844ab4a.

Resume loads and verifies the saved predictions, preserves the accepted crops and continues immediately after the last saved crop's position in the original shuffled candidate list. Any intervening rejected candidates after that saved position may be revisited. That is an operational deviation and must accompany the results.

The first attempt's exact transferred-byte count was not persisted at failure. It had a 256 MiB cap. The resumed attempt has a 128 MiB cap, giving a conservative cumulative bound of 384 MiB. This amends the original 256 MiB aggregate expectation. The sampling and model settings are retained, and no target scores were used to change them.
