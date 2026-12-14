# Locust user: sends real test images to /predict with no wait time,
# so the number of users = number of requests in flight (the concurrency level).

import random
from pathlib import Path

import numpy as np
from locust import HttpUser, constant, task

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "test_1000.npz"
_images = np.load(FIXTURES)["images"][:100].astype(np.float32) / 255.0
BODIES = [{"image": np.round(img, 4).tolist()} for img in _images]


class Client(HttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        self.client.post("/predict", json=random.choice(BODIES))
