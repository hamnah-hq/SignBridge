# SignBridge

A limited-vocabulary **Pakistan Sign Language (PSL) recognition prototype** with **Urdu output**.
A webcam feed is processed with MediaPipe hand tracking; the hand landmarks are classified by a
Random Forest (core model) and an MLP (comparison model); the recognized sign is shown with its
Urdu meaning in a simple OpenCV window.

> **Scope:** SignBridge is *not* a full PSL translator. It recognizes six selected signs from hand landmarks, one signer at a time, under the recording conditions represented in the dataset. See *Limitations*.

Course: Programming for AI, section BAI-3C, FAST-NUCES Karachi.
Group: Fizza Fatima (25K-0041), Hamnah Haq (25K-0046), Shamama Khan (25K-0016).

## How it works

```
webcam -> mirror frame -> MediaPipe Hands (21 landmarks per hand)
       -> normalize (wrist-relative, size-independent) -> 129 features
       -> Random Forest / MLP -> label + confidence
       -> majority vote over last 7 frames -> sign + Urdu meaning on screen
```

| Step | File |
|---|---|
| Landmark features | `signbridge/features.py` |
| MediaPipe wrapper, classifier wrapper, smoothing | `signbridge/recognizer.py` |
| Urdu text drawing (reshape + right-to-left) | `signbridge/urdu_text.py` |
| Settings and the list of supported signs | `signbridge/config.py` |
| Record the dataset | `collect_data.py` |
| Dataset summary | `dataset_stats.py` |
| Train models (person-wise split, tuning) | `train.py` |
| Evaluate and write all results | `evaluate.py` |
| Live application | `app.py` |
| Smoke tests (synthetic data only) | `tests/test_pipeline.py` |

## Setup

Python 3.9-3.12 (MediaPipe 0.10.21 does not support 3.13).

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # optional: checks the code runs (uses synthetic data)
```

## Workflow

1. **Select the signs.** The project currently supports six selected PSL signs, configured in `signbridge/config.py`. Their vocabulary was learned from the official Pakistan Sign Language dictionary: https://psl.org.pk/dictionary

2. **Collect participant data.** Run the collection script separately for each participant:
   ```bash
   python collect_data.py --person p1
   ```
   Replace `p1` with the participant code. Use the same code whenever collecting more data from the same participant.

   Controls:
   - `1–9`: Select a sign.
   - `SPACE`: Start or stop recording. A 2-second countdown is provided.
   - `Q`: Quit.

   The script saves each participant's data separately in `collected/`, for example, `collected/p1_landmarks.csv`.

3. **Combine the participant datasets.** After collecting the data, run:
   ```bash
   python combine_data.py
   ```
   This combines the participant CSV files into `data/landmarks.csv`, which is used for training and evaluation.

4. **Check the dataset.** Run:
   ```bash
   python dataset_stats.py
   ```
   This generates the dataset summary and a sample-count chart in `results/`.

5. **Train the models.** Run:
   ```bash
   python train.py --test-persons p4
   ```
   This uses p1, p2 and p3 for training and keeps p4 separate for testing.

6. **Evaluate the models.** Run:
   ```bash
   python evaluate.py
   ```
   Evaluation results, classification reports and plots are saved in `results/`.

7. **Run the live application.** Run:
   ```bash
   python app.py --model mlp
   ```
   The webcam application detects hand landmarks, predicts a sign and displays its Urdu meaning. Use the controls shown in the application.

For development only, `python train.py --dev-random-split` can be used for a quick check. Random frame splitting may place samples from the same participant in both training and testing, so these results must not be presented as new-signer performance.

## Pushing to GitHub and submitting

See `docs/GITHUB_GUIDE.md` (repository setup, commits by every member) and `report/REPORT_OUTLINE.md`
(report structure and pre-submission checklist). Viva practice: `docs/VIVA_PREP.md`.

## Evaluation design

* **Person-wise split.** Whole people are held out for testing, so the score shows how the model behaves
  for *new signers*. A random split of frames would leak near-identical frames into the test set.
* **Tuning without touching the test people.** Hyperparameters are chosen with `GroupKFold` over the
  training people only.
* **Metrics.** Accuracy, macro precision/recall/F1, per-sign report, confusion matrices.
* **Leave-one-person-out.** Every person is held out once, which gives a more stable estimate with so few people.
* **For comparison only:** the optimistic random-split accuracy, to show the effect of leakage.
* **Real-time:** processing time per frame and approximate FPS (from `app.py`), prediction latency per model.
* **Live trials:** success rate per sign from the trials logged in `app.py`.

No accuracy target is fixed in advance; the report states the numbers that were actually measured.

## Results

The models were evaluated using a participant-wise split. Participants p1, p2 and p3 were used for training, while participant p4 was kept separate for testing.

### Held-out Participant Results

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Random Forest | 71.7% | 70.4% | 65.0% | 62.5% |
| MLP | 78.7% | 78.9% | 73.8% | 73.8% |

The MLP achieved higher accuracy and macro F1 on the held-out participant in this evaluation. Results may vary between signers because the dataset contains only four participants.

### Additional Evaluation

Leave-one-person-out evaluation was also performed to examine model performance across all four participants. The results, classification reports, confusion matrices and other evaluation figures are available in the `results/` directory.

The random-split results are included for comparison only and are not used as evidence of performance on unseen participants.

## Limitations

* Small vocabulary, isolated signs only; no sentences and no continuous signing.
* Only hand shape and position are used: no motion over time, no facial expression, no body posture.
  Signs that depend on movement may not be separable from a single frame.
* Hand orientation is kept as part of the features, so strong camera-angle changes can hurt accuracy.
* Handedness: the model sees "left" and "right" hand slots separately, so a signer using the other hand
  than the training signers may be misread.
* The dataset is small and recorded by the group, so results show feasibility, not real-world reliability.

## Data and privacy

See `data/README.md`. The dataset stores only landmark coordinates, never images or video of the people.
