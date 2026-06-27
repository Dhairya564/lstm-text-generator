from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
import json
import numpy as np

SEQ_LENGTH = 100

# Load vocab
with open("vocab.json", "r") as f:
    vocab = json.load(f)

char2idx = vocab["char2idx"]
idx2char = {int(k): v for k, v in vocab["idx2char"].items()}
vocab_size = len(char2idx)

# Rebuild architecture
model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=64),  # remove input_length
    LSTM(128, return_sequences=True),
    Dropout(0.2),
    LSTM(128),
    Dropout(0.2),
    Dense(vocab_size, activation="softmax")
])

model.compile(loss="categorical_crossentropy", optimizer="adam")

# ✅ THIS IS THE FIX — build the model before loading weights
model.build(input_shape=(None, SEQ_LENGTH))

# Now load weights
model.load_weights("model_weights.weights.h5")
print("✅ Model loaded successfully!")

import re

def generate_text(seed, num_chars=400, temperature=1.0):
    # Clean seed same way as training data
    seed = seed.lower()
    seed = re.sub(r"[^a-z\s]", "", seed).strip()

    # Pad or trim to SEQ_LENGTH
    if len(seed) < SEQ_LENGTH:
        seed = seed.rjust(SEQ_LENGTH)
    else:
        seed = seed[-SEQ_LENGTH:]

    current_seq = seed
    output = ""

    for _ in range(num_chars):
        # Encode current window
        encoded = np.array([char2idx.get(c, 0) for c in current_seq]).reshape(1, SEQ_LENGTH)

        # Predict next character
        preds = model.predict(encoded, verbose=0)[0]

        # Temperature scaling
        preds = np.log(preds + 1e-10) / temperature
        preds = np.exp(preds) / np.sum(np.exp(preds))

        # Pick next character
        next_char = idx2char[np.random.choice(len(preds), p=preds)]
        output += next_char
        current_seq = current_seq[1:] + next_char  # slide window

    return output


# ── Run generation with different seeds and temperatures ──

seeds = [
    "to be or not to be",
    "all the worlds a stage",
    "shall i compare thee"
]

for seed in seeds:
    print(f"\n{'='*55}")
    print(f"SEED: '{seed}'")
    print(f"{'='*55}")

    for temp in [0.5, 1.0, 1.2]:
        print(f"\n--- Temperature {temp} ---")
        result = generate_text(seed, num_chars=300, temperature=temp)
        print(result)

# Save output to file for submission
with open("results.txt", "w", encoding="utf-8") as f:
    for seed in seeds:
        f.write(f"\n{'='*55}\n")
        f.write(f"SEED: '{seed}'\n")
        f.write(f"{'='*55}\n")
        for temp in [0.5, 1.0, 1.2]:
            f.write(f"\n--- Temperature {temp} ---\n")
            result = generate_text(seed, num_chars=300, temperature=temp)
            f.write(result + "\n")
            print(f"SEED: '{seed}' | Temp {temp} done")

print("\n✅ Results saved to results.txt")