# Neural-Notes

Welcome to Neural Notes! We are trying to identify the music instruments that are in a clip and when they begin playing.

## Dataset Folder Structure

If you want to train the model from scratch, you have to download all the data from here: [IRMAS Dataset](https://www.upf.edu/web/mtg/irmas). Make sure your datasets are organized in the following structure:

```text
project/
│
├── neural_notes.py
│
├── IRMAS-TestingData/
│   ├── Part1/
│   ├── Part2/
│   └── Part3/
│
└── IRMAS-TrainingData/
```

Additionally, all models should be under a file called models
```text
project/
│
├── neural_notes.py
│
├── models/
    ├── knn.pkl/
    ├── neural_network.pkl/
    └── ... (other pkl's)
```

## Usage

Run the full training and testing pipeline.
```bash
python neural_notes.py
```

Test the model using previously saved weights.
```bash
python neural_notes.py --weights saved
```

Retrain the model from scratch before testing.
```bash
python neural_notes.py --weights retrain
```

Test instrument detection and generates a timeline for the audio file.
```bash
python neural_notes.py timeline song.wav
```

Explain the model's prediction for a specific clip.
```bash
python neural_notes.py explain "poses-14"
```