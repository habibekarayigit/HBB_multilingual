# French MLMA provenance

The dataset is described by [Ousidhoum et al. (2019)](https://aclanthology.org/D19-1474/). The [authors' repository](https://github.com/HKUST-KnowComp/MLMA_hate_speech) supplies the dataset archive and the documented binary label mapping.

Save the [authors' public archive](https://raw.githubusercontent.com/HKUST-KnowComp/MLMA_hate_speech/master/hate_speech_mlma.zip) as `MLMA.zip` in a local input folder. Put the following metadata in its `source.json`:

```json
{
  "url": "https://raw.githubusercontent.com/HKUST-KnowComp/MLMA_hate_speech/master/hate_speech_mlma.zip",
  "sha256": "56db7efb1b64a2570f63d0cdb48d119c5e32eccff13f3c22bf17a4331956dc43"
}
```

Run `python Analysis/french_mlma_scores.py --pipeline "<project>/rerun/pipeline" --inputs "<local MLMA input folder>" --out "<local French work directory>"` in the project's PyTorch environment. It verifies the archive hash and checks a 64-item saved external batch for each checkpoint. Then run `python Analysis/r8_analysis.py --pipeline "<project>/rerun/pipeline" --fresh "<local French work directory>/fr_scores.npz" --fresh-only --out "<local French work directory>"`. Keep the texts and instance-level inputs local.
