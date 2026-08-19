from pathlib import Path

import yaml


class GestureVocabulary:

    def __init__(
        self,
        config_path="config/gestures.yaml"
    ):
        self.config_path = Path(config_path)

        with open(
            self.config_path,
            "r",
            encoding="utf-8"
        ) as f:

            config = yaml.safe_load(f)

        gestures = config["gestures"]

        self.name_to_id = {
            gesture["name"]: gesture["id"]
            for gesture in gestures
        }

        self.id_to_name = {
            gesture["id"]: gesture["name"]
            for gesture in gestures
        }

        self.key_to_name = {
            gesture["key"]: gesture["name"]
            for gesture in gestures
        }

    @property
    def num_classes(self):
        return len(self.name_to_id)

    def encode(self, name):
        return self.name_to_id[name]

    def decode(self, index):
        return self.id_to_name[index]