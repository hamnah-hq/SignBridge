# Dataset Card: SignBridge PSL Landmark Dataset

## Dataset Source

**Source:** Primary data collected by the SignBridge project group using `collect_data.py`, a webcam-based recording script with OpenCV and MediaPipe Hands.

The dataset was created by recording selected PSL vocabulary signs from four participants. The collected hand landmarks were processed into numerical feature vectors and stored in CSV format.

No external dataset was used to train the current models.

**Reference for sign vocabulary:** The signs were learned from an official Pakistan Sign Language reference page. [https://psl.org.pk/dictionary](https://psl.org.pk/dictionary)

## Dataset Contents

The combined dataset is stored in:

`data/landmarks.csv`

Each row represents one video frame in which at least one hand was detected. The collection script saves every third detected frame.

| Column                    | Meaning                                                           |
| ------------------------- | ----------------------------------------------------------------- |
| `person`                  |  Participant code (`p1`, `p2`, `p3`, `p4`)         |
| `sign`                    | Sign label corresponding to the classes in `signbridge/config.py` |
| `L0_x` ... `L20_z`        | Normalized landmarks for the left hand                            |
| `R0_x` ... `R20_z`        | Normalized landmarks for the right hand                           |
| `off_x`, `off_y`, `off_z` | Relative wrist offset when both hands are detected                |

Missing-hand landmark values and unavailable wrist offsets are represented by zeros.

**Normalization:** Landmark coordinates are wrist-relative and divided by hand size. The feature extraction process is implemented in `signbridge/features.py`.

The dataset stores numerical landmark coordinates rather than the original video recordings.

## Dataset Summary

- **Number of participants:** 4
- **Total samples:** 3,726
- **Number of sign classes:** 6

### Sign Labels and Urdu Meanings

| Sign Label | Urdu Meaning |
| ---------- | ------------ |
| Hello      | السلام علیکم |
| Thank you  | شکریہ        |
| Yes        | ہاں          |
| No         | نہیں         |
| Help       | مدد          |
| Water      | پانی         |

### Samples Per Participant

| Participant |   Samples |
| ----------- | --------: |
| p1          |     1,046 |
| p2          |     1,068 |
| p3          |     1,068 |
| p4          |       544 |
| **Total**   | **3,726** |

### Samples Per Sign

| Sign      |   Samples |
| --------- | --------: |
| Hello     |       707 |
| Help      |       605 |
| No        |       603 |
| Thank you |       561 |
| Water     |       651 |
| Yes       |       599 |
| **Total** | **3,726** |

## Recording Conditions

- **Recording device:** Laptop/PC webcam
- **Recording environment:** Different indoor environments
- **Lighting conditions:** Normal indoor lighting
- **Camera distance:** Approximately 1–2 feet from the webcam

**Participant consent:** All participants were informed about the data collection and agreed to participate.

## Known Limitations

- The dataset contains recordings from only four participants.
- The number of samples is not equally distributed across all participants and sign classes.
- Recordings were collected using a limited number of camera and environmental setups.
- Signs were recorded individually rather than as continuous sentences.
- Hand-landmark features do not capture facial expressions or full body posture.
- The dataset may not represent the full variation of Pakistan Sign Language users.

## Dataset Usage

The dataset is used to train and evaluate the Random Forest and MLP classification models.

For the main evaluation, participants p1, p2 and p3 were used for training, while p4 was kept separate for testing. This participant-wise split evaluates how the models perform on a signer whose samples were not included in training.
