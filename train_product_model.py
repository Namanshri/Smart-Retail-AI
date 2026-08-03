"""Train a compact Fashion-MNIST product classifier for the capstone demo."""
from pathlib import Path
import tensorflow as tf

MODEL_PATH = Path(__file__).parent / "models" / "fashion_mnist.keras"
MODEL_PATH.parent.mkdir(exist_ok=True)

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
x_train = (x_train.astype("float32") / 255.0)[..., None]
x_test = (x_test.astype("float32") / 255.0)[..., None]

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(x_train, y_train, validation_split=0.1, epochs=3, batch_size=128)
loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
model.save(MODEL_PATH)
print(f"Saved {MODEL_PATH}; test accuracy: {accuracy:.3f}")
